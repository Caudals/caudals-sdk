# Caudals for Terraform

Agents, rules and alerts of [Caudals](https://caudals.com), next to the rest of your infrastructure. For Terraform 1.0 or OpenTofu 1.6, and later.

## Install

It is not in the Terraform Registry yet. Download the zip of your system from the [releases](https://github.com/Caudals/caudals-sdk/releases) and leave it, without opening it, where Terraform looks first:

```bash
folder=~/.terraform.d/plugins/registry.terraform.io/caudals/caudals
mkdir -p $folder
curl -L --output-dir $folder -O https://github.com/Caudals/caudals-sdk/releases/download/terraform-v0.1.0/terraform-provider-caudals_0.1.0_linux_amd64.zip
```

For a Mac it ends in `darwin_arm64.zip` (`darwin_amd64.zip` with Intel), and for Windows in `windows_amd64.zip`, inside `%APPDATA%\terraform.d\plugins`. OpenTofu looks in `registry.opentofu.org` instead of `registry.terraform.io`.

## Use it

```hcl
terraform {
  required_providers {
    caudals = {
      source  = "caudals/caudals"
      version = "~> 0.1"
    }
  }
}

provider "caudals" {} # the key is in CAUDALS_API_KEY, with the scopes read and write

resource "caudals_agent" "patients" {
  slug = "patient-agent"
  name = "Patient agent"
}

resource "caudals_rule" "emergencies" {
  agent    = caudals_agent.patients.slug
  title    = "Sends an emergency to 112 before anything else"
  risk     = "legal"
  critical = true
}

resource "caudals_alert" "quality" {
  agent        = caudals_agent.patients.slug
  name         = "Fewer answers pass"
  measure      = "pass_rate"
  below        = 0.9
  window_hours = 24
  channels     = [{ kind = "email", to = "ana@halvia.example" }]
}
```

`terraform destroy` archives the agents and the rules, so nothing of their history is lost, and deletes the alerts.

## Bring what you have

```bash
terraform import caudals_agent.patients patient-agent
terraform import caudals_rule.emergencies patient-agent/R-12
terraform import caudals_alert.quality alert_id
```

Every attribute is in the [documentation](https://docs.caudals.com/sdks/terraform).
