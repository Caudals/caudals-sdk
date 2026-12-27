# frozen_string_literal: true

require_relative "caudals/version"
require_relative "caudals/settings"
require_relative "caudals/clean"
require_relative "caudals/api"
require_relative "caudals/exporter"
require_relative "caudals/span"
require_relative "caudals/client"

# Sends the traces of an AI agent to Caudals and calls its API.
#
#   caudals = Caudals.new(agent: "patient-agent")
#
#   caudals.trace("answer") do |turn|
#     turn.set_input(question)
#     reply = ...
#     turn.set_output(reply)
#     reply
#   end
module Caudals
  # The same as Caudals::Client.new.
  def self.new(**options)
    Client.new(**options)
  end
end
