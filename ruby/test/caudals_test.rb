# frozen_string_literal: true

require "minitest/autorun"
require "tempfile"
require_relative "../lib/caudals"

# Runs ../python/tests/mock_api.py, which behaves like the public API.
module Mock
  PROCESS = IO.popen([ENV["PYTHON"] || "python3", File.join(__dir__, "../../python/tests/mock_api.py")], "r+")
  URL = PROCESS.gets.strip

  def self.control(action, body = {})
    JSON.parse(Net::HTTP.post(URI("#{URL}/_mock/#{action}"), JSON.generate(body), "Content-Type" => "application/json").body)
  end
end

class CaudalsTest < Minitest::Test
  KEY = "caudals_sk_test_made_up"
  TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"

  class Quiet
    def warn(_text); end
  end

  def setup
    Caudals::Api.waits = [0, 0, 0]
    Mock.control("reset")
    @open = []
  end

  def teardown
    @open.each(&:close)
    assert_nil Caudals::Span.current
  end

  # The variables of the computer the tests run on are not seen.
  def start(**options)
    settings = Caudals::Settings.new("CAUDALS_CONFIG" => "no-such-file.json")
    @open << Caudals.new(**{ api_key: KEY, agent: "patient-agent", base_url: Mock::URL, logger: Quiet.new, flush_interval: 3600, settings: settings }.merge(options))
    @open.last
  end

  def events(caudals)
    assert caudals.flush, "events were left in the queue"
    Mock.control("events")
  end

  # The same turn as every other language: testdata/turn.json.
  def test_a_turn_becomes_the_events_every_language_sends
    caudals = start(environment: "staging", release: "2026.12.1", mask: ->(text) { text.gsub("ana@halvia.example", "[email]") })
    question = "Can I take ibuprofen? I am ana@halvia.example"
    reply = "It depends on your history. A doctor can tell you today."
    trace = caudals.trace("answer") do |turn|
      turn.set_input(question).set_session("c_81").set_user("p_2209").add_tags("web").set_metadata("plan", "basic")
      caudals.span(:retrieval, "search") do |search|
        search.set_retrieval("ibuprofen", [{ id: "leaflet-12", content: "Ibuprofen is not for people with a stomach ulcer.", score: 0.82, source: "leaflets" }])
      end
      caudals.span(:llm, "chat") do |chat|
        chat.set_input([{ role: "user", content: question }]).set_model("openai", "gpt-5-mini", temperature: 0.2)
        chat.set_usage(input: 812, output: 164).set_output(reply)
      end
      caudals.span(:agent, "booking") do |booking|
        booking.set_agent("booking").set_attribute("attempts", 1)
        book = caudals.span(:tool, "book")
        book.set_tool("book_consultation", arguments: { slot: "10:00", email: "ana@halvia.example" }, call_id: "call_1")
        book.set_error("SlotTaken", "That slot is taken").finish
      end
      turn.set_output(reply).trace_id
    end
    caudals.feedback(trace, score: 1, comment: "Thanks, ana@halvia.example", user: "p_2209")
    assert_equal JSON.parse(File.read(File.join(__dir__, "../../testdata/turn.json")))["events"], same_shape(events(caudals))
  end

  # Ids become names and times go, so that two runs can be compared.
  def same_shape(all)
    names = all.to_h { |event| [event["id"], { "trace" => "T", "feedback" => "F" }[event["type"]] || event["name"]] }
    all.each do |event|
      times = [event.delete("started_at"), event.delete("ended_at")]
      times.each { |time| assert_match(/\A\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z\z/, time) } unless event["type"] == "feedback"
      %w[id trace_id parent_id].each { |field| event[field] = names[event[field]] if event[field] }
    end
  end

  def test_a_step_with_no_turn_makes_one
    caudals = start
    assert_equal(7, caudals.span(:llm, "chat") { |span| span.set_input("Hello").set_output("Hi").set_session("c_1") && 7 })
    step, turn = events(caudals)
    assert_equal %w[trace chat Hello Hi c_1], turn.values_at("type", "name", "input", "output", "session_id")
    assert_equal turn["id"], step["trace_id"]
  end

  def test_what_the_block_raises_is_recorded_and_goes_on
    caudals = start
    assert_raises(ArgumentError) { caudals.trace("answer") { raise ArgumentError, "gone" } }
    turn = events(caudals).first
    assert_equal ["error", { "type" => "ArgumentError", "message" => "gone" }], turn.values_at("status", "error")
  end

  def test_new_threads_start_inside_the_step
    skip "from Ruby 3.2" unless Fiber.respond_to?(:[])
    caudals = start
    caudals.trace("answer") { 3.times.map { |i| Thread.new { caudals.span(:tool, "t#{i}") { sleep 0.01 } } }.each(&:join) }
    *steps, turn = events(caudals)
    assert_equal [turn["id"]] * 3, steps.map { |step| step["trace_id"] }
  end

  def test_the_mask_never_lets_the_original_out
    caudals = start(mask: ->(_) { raise "no" })
    caudals.trace("answer") { |turn| turn.set_input(question: "I am Ana") }
    assert_equal({ "question" => "[masking failed]" }, events(caudals).first["input"])
  end

  def test_strange_values_do_not_stop_the_program
    caudals = start
    itself = []
    itself << itself
    turn = caudals.trace("answer")
    turn.set_input(itself).set_output("ñ" * 256 * 1024).set_metadata(:odd, [Float::NAN, "\xFF".b, "caf\xE9", nil, :word])
    turn.finish
    turn.set_output("too late").finish
    all = events(caudals)
    assert_equal 1, all.size
    assert_equal ["NaN", "[1 bytes]", "caf\uFFFD", nil, "word"], all[0]["metadata"]["odd"]
    assert all[0]["output"].end_with?("ñ…[truncated]")
    assert_operator all[0]["output"].bytesize, :<=, 256 * 1024
  end

  def test_nothing_is_sent_without_a_key_an_agent_or_when_off
    [{ enabled: false }, { api_key: nil }, { agent: nil }, { sample_rate: 0 }].each do |options|
      caudals = start(**options)
      caudals.trace("answer") do |turn|
        caudals.span(:llm, "chat") { |chat| chat.set_input("Hello").set_error(IOError.new("no")) }
        turn.set_output("Hi").add_tags("web")
      end
      assert caudals.flush
    end
    assert_empty Mock.control("requests")
  end

  def test_sending_is_tried_again_and_never_twice
    caudals = start
    Mock.control("fail", path: "/v1/ingest", status: 503, times: 2)
    caudals.feedback(TRACE, score: 0)
    assert_equal 1, events(caudals).size
    assert_equal 3, Mock.control("requests").size
    Mock.control("fail", path: "/v1/ingest", status: 500, times: 4)
    caudals.feedback(TRACE, score: 1)
    caudals.flush
    assert_equal({ queued: 0, sent: 1, dropped: 0, failed: 1, rejected: 0 }, caudals.stats)
  end

  def test_a_refused_key_is_not_tried_again
    caudals = start(api_key: "caudals_sk_live_wrong")
    caudals.feedback(TRACE, score: 1)
    caudals.flush
    assert_equal 1, Mock.control("requests").size
    assert_equal 1, caudals.stats[:failed]
  end

  def test_a_full_queue_drops_the_oldest
    caudals = start(max_queue: 10)
    15.times { |i| caudals.feedback(TRACE, id: "f#{i}") }
    all = events(caudals)
    assert_equal [10, "f5", 5], [all.size, all.first["id"], caudals.stats[:dropped]]
  end

  def test_large_batches_are_split_and_compressed
    caudals = start
    Mock.control("fail", path: "/v1/ingest", status: 413, times: 1)
    40.times { |i| caudals.feedback(TRACE, id: "f#{i}", comment: "x" * 2000) }
    assert_equal 40, events(caudals).size
    all = Mock.control("requests")
    assert_equal [3, true, "Bearer #{KEY}"], [all.size, all[0]["gzipped"], all[0]["headers"]["authorization"]]
    assert all[0]["headers"]["user-agent"].start_with?("caudals-ruby/#{Caudals::VERSION}")
  end

  def test_events_leave_by_themselves_also_after_a_fork
    caudals = start(flush_interval: 0.02)
    caudals.feedback(TRACE, id: "parent")
    200.times { caudals.stats[:sent] == 1 ? break : sleep(0.01) }
    assert_equal 1, caudals.stats[:sent]
    return unless Process.respond_to?(:fork)

    Process.wait(fork do
      caudals.feedback(TRACE, id: "child")
      caudals.close
      exit!
    end)
    assert_equal(%w[parent child], Mock.control("events").map { |event| event["id"] })
  end

  def test_the_api
    api = start.api
    Mock.control("fail", path: "/v1/agents/patient-agent", status: 502, times: 1)
    assert_equal "patient-agent", api.get("/agents/patient-agent")["slug"]
    # The mock gives three at most in a page.
    dataset = api.list("/datasets").first["id"]
    assert_operator api.list("/datasets/#{dataset}/cases?version=latest").to_a.size, :>, 3
    assert_equal "triage", api.post("/agents", name: "Triage")["slug"]
    assert Mock.control("requests").last["headers"]["idempotency-key"]
    missing = assert_raises(Caudals::ApiError) { api.get("/agents/nobody") }
    assert_equal [404, "not_found"], [missing.status, missing.code]
    assert missing.request_id
    assert_equal 401, assert_raises(Caudals::ApiError) { start(api_key: nil).api.get("/me") }.status
    assert_equal 0, assert_raises(Caudals::ApiError) { start(base_url: "http://127.0.0.1:9").api.get("/me") }.status
  end

  def test_an_argument_wins_over_the_environment_and_that_over_the_file
    file = Tempfile.new
    file.write('{"api_key":"from-file","base_url":"https://file.example"}')
    file.close
    settings = Caudals::Settings.new("CAUDALS_CONFIG" => file.path)
    assert_equal ["from-file", "https://file.example"], [settings.key(nil), settings.base(nil)]
    settings = Caudals::Settings.new("CAUDALS_CONFIG" => file.path, "CAUDALS_API_KEY" => "from-env", "CAUDALS_BASE_URL" => "https://env.example/", "CAUDALS_ENABLED" => "No")
    assert_equal ["from-env", "https://env.example", "argument"], [settings.key(nil), settings.base(nil), settings.key("argument")]
    assert settings.off?
  end
end
