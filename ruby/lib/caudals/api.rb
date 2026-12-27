# frozen_string_literal: true

require "json"
require "net/http"
require "securerandom"
require "stringio"
require "uri"
require "zlib"

module Caudals
  # An answer of the API that is not a success, or no answer at all, which has status 0.
  class ApiError < StandardError
    attr_reader :status, :code, :request_id

    def initialize(status, code, message, request_id = nil)
      super("#{"#{status} " unless status.zero?}#{code}: #{message}#{" (request #{request_id})" if request_id}")
      @status = status
      @code = code
      @request_id = request_id
    end
  end

  # Calls https://docs.caudals.com/api. Paths go without /v1, such as "/agents/patient-agent/topics". An answer comes as
  # hashes and arrays, with the names as strings.
  #
  # It tries again on 429, 5xx and network errors, and a write that is tried twice counts once. Anything else that is
  # not a success raises an ApiError.
  class Api
    USER_AGENT = "caudals-ruby/#{VERSION} (ruby #{RUBY_VERSION}; #{RUBY_PLATFORM})"
    NETWORK = [SystemCallError, SocketError, IOError, Timeout::Error, OpenSSL::SSL::SSLError, Net::ProtocolError].freeze
    LONGEST_WAIT = 30
    @waits = [0.5, 1, 2]
    class << self
      attr_accessor :waits # :nodoc:
    end

    attr_reader :key, :base # :nodoc:

    def initialize(api_key: nil, base_url: nil, settings: Settings.new)
      @key = settings.key(api_key)
      @base = settings.base(base_url)
    end

    # What is at a path.
    def get(path)
      call(Net::HTTP::Get, path)
    end

    # Sends something to a path.
    def post(path, body = nil)
      call(Net::HTTP::Post, path, body)
    end

    # Changes what is at a path.
    def patch(path, body)
      call(Net::HTTP::Patch, path, body)
    end

    # Replaces what is at a path.
    def put(path, body)
      call(Net::HTTP::Put, path, body)
    end

    # Deletes what is at a path.
    def delete(path)
      call(Net::HTTP::Delete, path)
      nil
    end

    # Everything at a path, page after page, as you go over it.
    def list(path)
      return enum_for(:list, path) unless block_given?

      path += "#{path.include?("?") ? "&" : "?"}#{"limit=200&" unless path =~ /[?&]limit=/}"
      cursor = ""
      while cursor
        page = get(path + (cursor.empty? ? "" : "cursor=#{URI.encode_www_form_component(cursor)}"))
        page.fetch("data", []).each { |item| yield item }
        cursor = page["next_cursor"]
      end
    end

    # The answer, whatever it is. Raises when there is none.
    def send_request(kind, path, body, write: false) # :nodoc:
      address = URI("#{base}/v1#{path}")
      request = kind.new(address, headers(write))
      if body
        request["Content-Type"] = "application/json"
        request["Content-Encoding"] = "gzip" if body.bytesize > 16 * 1024
        request.body = body.bytesize > 16 * 1024 ? Zlib.gzip(body, level: 1) : body
      end
      attempt = 0
      begin
        answer = Net::HTTP.start(address.host, address.port, use_ssl: address.scheme == "https", open_timeout: 10, read_timeout: 30, max_retries: 0) { |http| http.request(request) }
        status = answer.code.to_i
        raise Again, answer["Retry-After"] if (status == 429 || status >= 500) && attempt < Api.waits.size

        answer
      rescue Again, *NETWORK => e
        raise if attempt >= Api.waits.size

        sleep([Api.waits[attempt], e.is_a?(Again) ? [e.message.to_f, LONGEST_WAIT].min : 0].max)
        attempt += 1
        retry
      end
    end

    def problem(answer) # :nodoc:
      error = begin
        JSON.parse(answer.body).fetch("error")
      rescue StandardError
        {}
      end
      ApiError.new(answer.code.to_i, error["code"] || "http_#{answer.code}", error["message"] || "The call failed.", answer["x-request-id"])
    end

    private

    class Again < StandardError; end
    private_constant :Again

    def headers(write)
      all = { "Authorization" => "Bearer #{key}", "Accept" => "application/json", "User-Agent" => USER_AGENT }
      all["Idempotency-Key"] = SecureRandom.uuid if write
      all
    end

    def call(kind, path, body = nil)
      raise ApiError.new(401, "unauthenticated", "No API key. Set CAUDALS_API_KEY or run `caudals login`.") unless key

      begin
        answer = send_request(kind, path, body && JSON.generate(body), write: kind != Net::HTTP::Get)
      rescue *NETWORK => e
        raise ApiError.new(0, "unreachable", "Could not reach #{base}: #{e.message}")
      end
      raise problem(answer) if answer.code.to_i >= 300

      answer.body.to_s.empty? ? {} : JSON.parse(answer.body)
    end
  end
end
