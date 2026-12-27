# frozen_string_literal: true

require "time"

module Caudals
  # Values as JSON, with every text masked and cut to size.
  class Clean # :nodoc:
    LONGEST = 256 * 1024
    CUT = "…[truncated]"
    DEEPEST = 64

    def initialize(mask, logger)
      @mask = mask
      @logger = logger
    end

    def value(value)
      copy(value, 0)
    rescue StandardError, SystemStackError
      "[not serializable]"
    end

    def text(value)
      value = value.to_s
      return "[#{value.bytesize} bytes]" if value.encoding == Encoding::BINARY && !value.ascii_only?

      value = value.encode(Encoding::UTF_8, invalid: :replace, undef: :replace).scrub
      if @mask && !value.empty?
        begin
          value = @mask.call(value).to_s
        rescue StandardError => e
          @logger.warn("caudals: the mask failed, so texts are replaced: #{e.class}") unless @warned
          @warned = true
          return "[masking failed]"
        end
      end
      return value if value.bytesize <= LONGEST

      value.byteslice(0, LONGEST - CUT.bytesize).scrub("") + CUT
    end

    private

    def copy(value, depth)
      return "[too deep]" if depth > DEEPEST

      case value
      when nil, true, false, Integer then value
      when Float then value.finite? ? value : value.to_s
      when Numeric then value.to_f
      when Time then value.getutc.iso8601(3)
      when Exception then text(value.message)
      when String, Symbol then text(value)
      when Hash then value.each_with_object({}) { |(key, inner), all| all[key.to_s] = copy(inner, depth + 1) }
      when Array then value.map { |inner| copy(inner, depth + 1) }
      else value.respond_to?(:to_h) ? copy(value.to_h, depth + 1) : text(value)
      end
    end
  end
end
