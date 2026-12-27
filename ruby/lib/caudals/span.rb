# frozen_string_literal: true

require "securerandom"

module Caudals
  # One step, or the whole turn when it comes from the outermost Client#trace. Its set_ methods give the span back, so
  # they can be chained, and none of them raises.
  class Span
    KINDS = %w[llm tool retrieval agent handoff guardrail embedding rerank chain function event].freeze

    # The id of the step.
    attr_reader :id
    attr_reader :client, :turn, :recording # :nodoc:

    # The innermost step that is open, or nil. From Ruby 3.2, new threads and fibers start inside it.
    def self.current
      Fiber.respond_to?(:[]) ? Fiber[:caudals_span] : Thread.current[:caudals_span]
    end

    def self.current=(span) # :nodoc:
      Fiber.respond_to?(:[]=) ? Fiber[:caudals_span] = span : Thread.current[:caudals_span] = span
    end

    def self.turn(client, name) # :nodoc:
      new(client, nil, client.recording?, false,
          "type" => "trace", "id" => SecureRandom.hex(16), "name" => name.to_s, "agent" => client.agent,
          "environment" => client.environment, "release" => client.release)
    end

    def self.step(client, kind, name) # :nodoc:
      around = current
      kind = KINDS.include?(kind.to_s) ? kind.to_s : "function"
      name = kind if name.to_s.empty?
      turn = around ? around.turn : turn(client, name)
      new(turn.client, turn, turn.recording, around.nil?,
          "type" => "span", "id" => SecureRandom.hex(8), "trace_id" => turn.id, "kind" => kind, "name" => name.to_s,
          "parent_id" => (around.id if around && around != turn))
    end

    def initialize(client, turn, recording, mirrored, event) # :nodoc:
      @client = client
      @turn = turn || self # the whole turn. Itself, when this is it
      @recording = recording
      @mirrored = mirrored # opened with no turn around it, so the turn says the same as it does
      @id = event["id"]
      @event = event.merge("started_at" => now, "status" => "ok").compact
      @lock = Mutex.new
    end

    def open # :nodoc:
      @before = Span.current
      Span.current = self
    end

    # The id of the whole turn. Keep it next to the answer to record feedback later.
    def trace_id
      turn.id
    end

    # Records what went in: a text, a number, or hashes and arrays of them.
    def set_input(value)
      set("input", value)
    end

    # Records what came out.
    def set_output(value)
      set("output", value)
    end

    # Records the model of a call, with parameters such as the temperature.
    def set_model(provider, name, **parameters)
      join("model", { "provider" => provider, "name" => name, "parameters" => (parameters if parameters.any?) }.compact)
    end

    # Records the tokens of a call to a model. Without a cost in dollars, Caudals works it out from its prices.
    def set_usage(input: nil, output: nil, cached: nil, reasoning: nil, cost: nil)
      set("usage", { input_tokens: input, output_tokens: output, cached_input_tokens: cached, reasoning_tokens: reasoning, cost_usd: cost }.compact)
    end

    # Records a call to a tool, and what it answered.
    def set_tool(name, arguments: nil, result: nil, call_id: nil)
      join("tool", { "name" => name, "arguments" => arguments, "result" => result, "call_id" => call_id }.compact)
    end

    # Records a search and the documents it found: hashes with id, content, score, source and metadata.
    def set_retrieval(query, documents)
      join("retrieval", "query" => query, "documents" => documents)
    end

    # Records which of your agents does this step.
    def set_agent(name)
      join("agent", "name" => name)
    end

    # Records that this agent hands the conversation to another.
    def set_handoff(to)
      join("agent", "handoff_to" => to)
    end

    # Records anything else about the step.
    def set_attribute(key, value)
      join("attributes", key => value)
    end

    # Records that the step failed, with an exception or with a type and a message of your own.
    def set_error(error, message = nil)
      type = error.is_a?(Exception) ? error.class.name : error
      message = @client.clean.text(message || (error.is_a?(Exception) ? error.message : error))
      change { |event| event.merge!("status" => "error", "error" => { "type" => type.to_s, "message" => message }) }
    end

    # Puts the turn in a conversation.
    def set_session(id)
      on_turn { |event| event["session_id"] = id.to_s if id }
    end

    # Says who the turn is for.
    def set_user(id)
      on_turn { |event| event["user_id"] = id.to_s if id }
    end

    # Records something about the whole turn.
    def set_metadata(key, value)
      turn.join("metadata", key => value)
      self
    end

    # Adds tags to the whole turn.
    def add_tags(*tags)
      on_turn { |event| event["tags"] = (event["tags"] || []) + tags.flatten.map(&:to_s) if tags.any? }
    end

    # Ends the step and queues it. A block does it by itself.
    def finish
      Span.current = @before if Span.current.equal?(self)
      @lock.synchronize do
        return if @ended

        @ended = true
        @event["ended_at"] = now
      end
      @client.emit(@event) if @recording
      return unless @mirrored

      turn.mirror(@event)
      turn.finish
    end

    protected

    def join(field, more)
      return self unless @recording

      more = @client.clean.value(more)
      change { |event| event[field] = (event[field] || {}).merge(more) if more.is_a?(Hash) }
    end

    def change
      @lock.synchronize { yield @event unless @ended } if @recording
      self
    end

    def mirror(step)
      change { |event| event.merge!(step.slice("input", "output", "error").merge(event.slice("input", "output", "error")), step.slice("status", "started_at")) }
    end

    private

    def on_turn(&block)
      turn.change(&block)
      self
    end

    def set(field, value)
      return self if !@recording || value.nil?

      value = @client.clean.value(value)
      change { |event| event[field] = value }
    end

    def now
      Time.now.utc.iso8601(3)
    end
  end
end
