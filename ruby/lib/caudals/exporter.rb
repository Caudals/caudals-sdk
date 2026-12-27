# frozen_string_literal: true

module Caudals
  # Queues events and sends them every second, or as soon as there are a hundred.
  class Exporter # :nodoc:
    MOST_EVENTS = 1000
    MOST_BYTES = 4_500_000 # the API takes 5 MB
    SOON = 100

    def initialize(api, logger, every, limit)
      @api = api
      @logger = logger
      @every = every
      @limit = limit
      start_over
      at_exit { stop(5) }
    end

    def add(event)
      text = JSON.generate(event)
      start_over if @process != Process.pid # a thread does not survive a fork
      @lock.synchronize do
        return if @stopped
        if text.bytesize > MOST_BYTES
          @count[:failed] += 1
          return @logger.warn("caudals: dropped an event larger than 4.5 MB")
        end
        if @queue.size >= @limit
          @queue.shift
          @count[:dropped] += 1
          @logger.warn("caudals: the queue is full, so the oldest events are dropped: #{@count[:dropped]} so far") if @count[:dropped] % 1000 == 1
        end
        @queue << text
        @thread = Thread.new { run } unless @thread&.alive?
        @changed.signal if @queue.size >= SOON
      end
    end

    # True when nothing is left.
    def flush(seconds)
      return true if @process != Process.pid

      worker = Thread.new { drain }
      worker.report_on_exception = false
      !worker.join(seconds).nil? && stats[:queued].zero?
    end

    def stop(seconds)
      return if @stopped || @process != Process.pid

      @stopped = true
      flush(seconds)
      @thread&.kill
    end

    def stats
      @lock.synchronize { @count.merge(queued: @queue.size) }
    end

    private

    def start_over
      @process = Process.pid
      @lock = Mutex.new
      @sending = Mutex.new # one request at a time
      @changed = ConditionVariable.new
      @queue = []
      @thread = nil
      @stopped = false
      @count = { queued: 0, sent: 0, dropped: 0, failed: 0, rejected: 0 }
    end

    def run
      loop do
        @lock.synchronize { @changed.wait(@lock, @every) if @queue.size < SOON }
        drain
      end
    end

    # Sends until the queue is empty. When it returns, nothing is on its way.
    def drain
      @sending.synchronize do
        until (batch = take).empty?
          begin
            post(batch)
          rescue StandardError => e
            count(failed: batch.size)
            @logger.warn("caudals: could not send #{batch.size} events to #{@api.base}: #{e.message}")
          end
        end
      end
    end

    def take
      @lock.synchronize do
        size = 0
        fits = @queue.take(MOST_EVENTS).take_while.with_index { |text, i| (size += text.bytesize + 1) <= MOST_BYTES || i.zero? }
        @queue.shift(fits.size)
      end
    end

    def post(batch)
      answer = @api.send_request(Net::HTTP::Post, "/ingest", %({"sdk":{"name":"caudals-ruby","version":"#{VERSION}"},"events":[#{batch.join(",")}]}))
      status = answer.code.to_i
      if status < 300
        bad = JSON.parse(answer.body)["rejected"] || []
        @logger.warn("caudals: #{bad.size} events were rejected, the first: #{bad.first["message"]}") if bad.any?
        count(sent: batch.size, rejected: bad.size)
      elsif status == 413 && batch.size > 1
        batch.each_slice((batch.size + 1) / 2) { |half| post(half) }
      else
        key = [401, 403].include?(status)
        @logger.warn("caudals: #{key ? "the API key was refused, so events are dropped until it is right" : "could not send events"}: #{@api.problem(answer).message}") unless key && @refused
        @refused ||= key
        count(failed: batch.size)
      end
    end

    def count(**more)
      @lock.synchronize { more.each { |name, number| @count[name] += number } }
    end
  end
end
