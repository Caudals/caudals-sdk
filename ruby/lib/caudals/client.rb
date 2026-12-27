# frozen_string_literal: true

module Caudals
  # Sends traces. Make one when the program starts and share it. Tracing never stops your program: what goes wrong goes
  # to the logger. What is queued is sent when the program ends.
  class Client
    # Calls the rest of Caudals with the same key.
    attr_reader :api
    attr_reader :agent, :environment, :release, :clean # :nodoc:

    # What you leave out is read from the environment: CAUDALS_API_KEY, CAUDALS_BASE_URL, CAUDALS_AGENT,
    # CAUDALS_ENVIRONMENT (production), CAUDALS_RELEASE and CAUDALS_ENABLED. It never fails: without a key it warns and
    # sends nothing.
    #
    # sample_rate:: the share of the traces to send, from 0 to 1
    # mask::        sees every text of the inputs, outputs, comments, attributes and metadata before it is queued
    # logger::      anything with a warn method, such as Rails.logger
    def initialize(agent: nil, api_key: nil, base_url: nil, environment: nil, release: nil, enabled: true, sample_rate: 1,
                   mask: nil, logger: Kernel, flush_interval: 1, max_queue: 10_000, settings: Settings.new)
      @agent = settings.get(agent, "CAUDALS_AGENT")
      @environment = settings.get(environment, "CAUDALS_ENVIRONMENT") || "production"
      @release = settings.get(release, "CAUDALS_RELEASE")
      @sample_rate = sample_rate
      @logger = logger
      @clean = Clean.new(mask, logger)
      @api = Api.new(api_key: api_key, base_url: base_url, settings: settings)
      return if !enabled || settings.off?

      if @api.key
        @exporter = Exporter.new(@api, logger, flush_interval, max_queue)
      else
        logger.warn("caudals: no API key. Set CAUDALS_API_KEY or run `caudals login`. Nothing will be sent.")
      end
    end

    # The same client for another of your agents.
    def for_agent(slug)
      dup.tap { |other| other.instance_variable_set(:@agent, slug) }
    end

    # Opens a turn: what your agent does to answer once. Inside another one, it is a step of it. With a block, it ends by
    # itself, records what is raised and gives back what the block does. Without one, call Span#finish.
    def trace(name, &block)
      around(Span.current ? Span.step(self, "function", name) : Span.turn(self, name), &block)
    end

    # Opens a step: a call to a model, a tool, a search. With no turn around it, it makes one that mirrors it.
    def span(kind, name = nil, &block)
      around(Span.step(self, kind, name), &block)
    end

    # Records what somebody thinks of the answer of a trace, and gives its id. The score is 1 for a thumbs up and 0 for a
    # thumbs down.
    def feedback(trace_id, score: nil, comment: nil, correction: nil, value: nil, name: nil, user: nil, span: nil, source: nil, id: nil)
      id ||= SecureRandom.uuid
      emit({ "type" => "feedback", "id" => id, "trace_id" => trace_id, "score" => score, "value" => value, "name" => name,
             "comment" => comment && clean.text(comment), "correction" => correction && clean.text(correction),
             "user_id" => user, "span_id" => span, "source" => source }.compact)
      id
    end

    # Sends what is queued, waiting for some seconds at most. True when nothing is left.
    def flush(seconds = 5)
      @exporter ? @exporter.flush(seconds) : true
    end

    # Sends what is queued, for some seconds at most, and stops.
    def close(seconds = 5)
      @exporter&.stop(seconds)
    end

    # What became of the events.
    def stats
      @exporter ? @exporter.stats : { queued: 0, sent: 0, dropped: 0, failed: 0, rejected: 0 }
    end

    def recording? # :nodoc:
      return false if @exporter.nil? || (@sample_rate < 1 && rand >= @sample_rate)
      return true if @agent

      @logger.warn("caudals: no agent is set, so traces are not sent. Set agent: or CAUDALS_AGENT.") unless @warned
      @warned = true
      false
    end

    def emit(event) # :nodoc:
      @exporter&.add(event)
    rescue StandardError => e
      @logger.warn("caudals: could not queue an event: #{e.message}")
    end

    private

    def around(span)
      span.open
      return span unless block_given?

      begin
        yield span
      rescue Exception => e # rubocop:disable Lint/RescueException
        span.set_error(e)
        raise
      ensure
        span.finish
      end
    end
  end
end
