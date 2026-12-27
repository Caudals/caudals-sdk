# frozen_string_literal: true

require_relative "lib/caudals/version"

Gem::Specification.new do |spec|
  spec.name = "caudals"
  spec.version = Caudals::VERSION
  spec.summary = "Sends the traces of an AI agent to Caudals and calls its API."
  spec.authors = ["Caudals"]
  spec.email = ["hello@caudals.com"]
  spec.homepage = "https://docs.caudals.com/sdks/ruby"
  spec.license = "Apache-2.0"
  spec.required_ruby_version = ">= 3.0"
  spec.metadata = {
    "source_code_uri" => "https://github.com/Caudals/caudals-sdk/tree/main/ruby",
    "changelog_uri" => "https://github.com/Caudals/caudals-sdk/blob/main/ruby/CHANGELOG.md",
    "rubygems_mfa_required" => "true"
  }
  # No dependencies: only what comes with Ruby.
  spec.files = Dir.chdir(__dir__) { Dir["lib/**/*.rb"] + %w[README.md CHANGELOG.md LICENSE] }
end
