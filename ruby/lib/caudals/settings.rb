# frozen_string_literal: true

require "json"

module Caudals
  # An argument wins over the environment, which wins over the file that `caudals login` writes.
  class Settings # :nodoc:
    def initialize(environment = ENV)
      @environment = environment
    end

    def get(argument, name)
      [argument, @environment[name]].map { |value| value.to_s.strip }.find { |value| !value.empty? }
    end

    def key(argument)
      get(argument, "CAUDALS_API_KEY") || file["api_key"]
    end

    def base(argument)
      (get(argument, "CAUDALS_BASE_URL") || file["base_url"] || "https://api.caudals.com").sub(%r{/+\z}, "")
    end

    def off?
      %w[false 0 no off].include?(get(nil, "CAUDALS_ENABLED").to_s.downcase)
    end

    private

    def file
      @file ||= begin
        folder = get(nil, "XDG_CONFIG_HOME") || File.join(Dir.home, ".config")
        found = JSON.parse(File.read(get(nil, "CAUDALS_CONFIG") || File.join(folder, "caudals", "config.json")))
        found.is_a?(Hash) ? found : {}
      rescue StandardError
        {}
      end
    end
  end
end
