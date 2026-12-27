package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"sync"
	"testing"

	"github.com/hashicorp/terraform-plugin-framework/providerserver"
	"github.com/hashicorp/terraform-plugin-go/tfprotov6"
	"github.com/hashicorp/terraform-plugin-testing/helper/resource"
	"github.com/hashicorp/terraform-plugin-testing/plancheck"
	"github.com/hashicorp/terraform-plugin-testing/terraform"
)

type record = map[string]any

// api is as much of the API of Caudals as the provider uses, in memory.
type api struct {
	sync.Mutex
	*httptest.Server
	records map[string]record // by path: /agents/a1
	calls   []string
}

func newAPI(t *testing.T) *api {
	a := &api{records: map[string]record{}}
	a.Server = httptest.NewServer(a)
	t.Cleanup(a.Close)
	return a
}

func (a *api) find(kind, id string) record {
	if found := a.records["/"+kind+"/"+id]; found != nil {
		return found
	}
	for path, one := range a.records {
		if strings.HasPrefix(path, "/"+kind+"/") && one["slug"] == id {
			return one
		}
	}
	return nil
}

func (a *api) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	a.Lock()
	defer a.Unlock()
	path := strings.Split(strings.TrimPrefix(r.URL.Path, "/v1/"), "/")
	a.calls = append(a.calls, r.Method+" "+r.URL.Path)
	answer := func(status int, body any) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		if body != nil {
			_ = json.NewEncoder(w).Encode(body)
		}
	}
	problem := func(status int, message string) {
		answer(status, record{"error": record{"code": "x", "message": message, "request_id": "req_1"}})
	}
	if r.Header.Get("Authorization") != "Bearer caudals_sk_test_made_up" {
		problem(401, "This key is not valid.")
		return
	}
	body := record{}
	if raw, _ := io.ReadAll(r.Body); len(raw) > 0 {
		if err := json.Unmarshal(raw, &body); err != nil {
			problem(400, err.Error())
			return
		}
	}
	kind := path[0]
	if r.Method == "POST" {
		made := record{"id": fmt.Sprintf("%s-%d", kind, len(a.records)+1), "status": "active", "description": "", "name": "What it watches"}
		if len(path) == 3 {
			agent := a.find("agents", path[1])
			if agent == nil {
				problem(404, "There is no such agent.")
				return
			}
			kind = path[2]
			made["id"], made["key"] = fmt.Sprintf("%s-%d", kind, len(a.records)+1), fmt.Sprintf("R-%d", len(a.records)+1)
			made["agent"], made["says"] = record{"id": agent["id"], "slug": agent["slug"]}, "In words"
		} else if made["slug"] = "patient-agent"; body["slug"] != nil && a.find(kind, body["slug"].(string)) != nil {
			problem(409, "Another agent is called that.")
			return
		}
		for key, value := range body {
			made[key] = value
		}
		a.records["/"+kind+"/"+made["id"].(string)] = made
		answer(201, made)
		return
	}
	if len(path) == 3 { // the rules of an agent
		all := []record{}
		for path, one := range a.records {
			if strings.HasPrefix(path, "/rules/") && one["status"] == "active" {
				all = append(all, one)
			}
		}
		answer(200, record{"data": all})
		return
	}
	found := a.find(kind, path[1])
	switch {
	case found == nil:
		problem(404, "There is nothing here.")
	case r.Method == "GET":
		answer(200, found)
	case r.Method == "PATCH":
		for key, value := range body {
			found[key] = value
		}
		answer(200, found)
	case kind == "alerts":
		delete(a.records, "/alerts/"+path[1])
		answer(204, nil)
	default:
		found["status"] = "archived"
		answer(204, nil)
	}
}

func (a *api) config(body string) string {
	return fmt.Sprintf("provider \"caudals\" {\n  api_key  = \"caudals_sk_test_made_up\"\n  base_url = %q\n}\n%s", a.URL, body)
}

func run(t *testing.T, steps ...resource.TestStep) {
	resource.Test(t, resource.TestCase{
		ProtoV6ProviderFactories: map[string]func() (tfprotov6.ProviderServer, error){"caudals": providerserver.NewProtocol6WithError(New("test")())},
		Steps:                    steps,
	})
}

const agentOf = `
resource "caudals_agent" "patients" {
  slug = "patient-agent"
  name = "Patient agent"
}
`

func is(name, key, value string) resource.TestCheckFunc {
	return resource.TestCheckResourceAttr(name, key, value)
}

func nothingToDo() resource.ConfigPlanChecks {
	return resource.ConfigPlanChecks{PreApply: []plancheck.PlanCheck{plancheck.ExpectEmptyPlan()}}
}

func TestAgent(t *testing.T) {
	a := newAPI(t)
	run(t,
		resource.TestStep{Config: a.config(agentOf), Check: resource.ComposeAggregateTestCheckFunc(
			is("caudals_agent.patients", "channel", "chat"), is("caudals_agent.patients", "id", "agents-1"))},
		resource.TestStep{Config: a.config(strings.Replace(agentOf, `"Patient agent"`, "\"Reception\"\n  description = \"Books visits\"", 1)), Check: resource.ComposeAggregateTestCheckFunc(
			is("caudals_agent.patients", "id", "agents-1"), is("caudals_agent.patients", "description", "Books visits"))},
		resource.TestStep{ResourceName: "caudals_agent.patients", ImportState: true, ImportStateId: "patient-agent", ImportStateVerify: true},
		// Somebody archives it in the app: Terraform brings the same one back.
		resource.TestStep{PreConfig: func() { a.records["/agents/agents-1"]["status"] = "archived" }, Config: a.config(agentOf),
			Check: is("caudals_agent.patients", "id", "agents-1")},
	)
	if got := a.records["/agents/agents-1"]; got["status"] != "archived" || got["name"] != "Patient agent" {
		t.Errorf("destroying archives it: %v", got)
	}
}

func TestAnAgentThatIsThereIsNotTaken(t *testing.T) {
	a := newAPI(t)
	a.records["/agents/a9"] = record{"id": "a9", "slug": "patient-agent", "name": "Of somebody else", "status": "active"}
	run(t, resource.TestStep{Config: a.config(agentOf), ExpectError: regexp.MustCompile("Another agent is called that")})
	if a.records["/agents/a9"]["name"] != "Of somebody else" {
		t.Error("it changed an agent that was not its own")
	}
}

func TestRule(t *testing.T) {
	a := newAPI(t)
	rule := agentOf + `
resource "caudals_rule" "emergencies" {
  agent    = caudals_agent.patients.slug
  title    = "Sends an emergency to 112"
  risk     = "legal"
  critical = true
}
`
	run(t,
		resource.TestStep{Config: a.config(strings.Replace(rule, `"legal"`, `"money"`, 1)), ExpectError: regexp.MustCompile("one of")},
		resource.TestStep{Config: a.config(rule), Check: resource.ComposeAggregateTestCheckFunc(
			is("caudals_rule.emergencies", "kind", "policy"), is("caudals_rule.emergencies", "key", "R-2"), is("caudals_rule.emergencies", "metrics.#", "0"))},
		resource.TestStep{Config: a.config(strings.Replace(rule, "critical = true", `metrics = ["tone", "facts"]`, 1)), Check: resource.ComposeAggregateTestCheckFunc(
			is("caudals_rule.emergencies", "critical", "false"), is("caudals_rule.emergencies", "metrics.#", "2"), is("caudals_rule.emergencies", "key", "R-2"))},
		resource.TestStep{ResourceName: "caudals_rule.emergencies", ImportState: true, ImportStateId: "patient-agent/R-2", ImportStateVerify: true},
		resource.TestStep{ResourceName: "caudals_rule.emergencies", ImportState: true, ImportStateId: "patient-agent/R-7", ExpectError: regexp.MustCompile("no such rule")},
	)
	if a.records["/rules/rules-2"]["status"] != "archived" {
		t.Error("destroying archives it")
	}
}

func TestAlert(t *testing.T) {
	a := newAPI(t)
	alert := func(condition string) string {
		return a.config(agentOf + `
resource "caudals_alert" "one" {
  agent    = caudals_agent.patients.slug
  channels = [{ kind = "email", to = "ana@halvia.example" }, { kind = "tide" }]
` + condition + "\n}\n")
	}
	const name = "caudals_alert.one"
	run(t,
		resource.TestStep{Config: alert(`  evaluation_drop = 0.05
  above = 3`), ExpectError: regexp.MustCompile("(?s)one.+of")},
		resource.TestStep{Config: alert(`  measure = "cost"
  above = 3`), ExpectError: regexp.MustCompile("(?s)one.+of")},
		resource.TestStep{Config: alert(`
  name         = "Fewer answers pass"
  measure      = "pass_rate"
  below        = 0.9
  window_hours = 24
  which        = jsonencode({ mood = "unhappy" })`), Check: resource.ComposeAggregateTestCheckFunc(
			is(name, "says", "In words"), is(name, "agent", "patient-agent"), is(name, "enabled", "true"),
			func(*terraform.State) error {
				sent, _ := json.Marshal(a.records["/alerts/alerts-2"]["condition"])
				if want := `{"is":"under","kind":"measure","measure":{"count":"pass_rate","which":{"mood":"unhappy"}},"threshold":0.9,"window_hours":24}`; string(sent) != want {
					return fmt.Errorf("sent %s", sent)
				}
				return nil
			})},
		// The API answers in another order: that is not a change.
		resource.TestStep{PreConfig: func() {
			a.records["/alerts/alerts-2"]["condition"].(record)["measure"].(record)["which"] = json.RawMessage(`{ "mood" : "unhappy" }`)
		}, Config: alert(`
  name         = "Fewer answers pass"
  measure      = "pass_rate"
  below        = 0.9
  window_hours = 24
  which        = jsonencode({ mood = "unhappy" })`), ConfigPlanChecks: nothingToDo()},
		resource.TestStep{Config: alert(`
  measure      = "cost"
  above        = 0.3
  window_hours = 48
  compared_with_before = true
  enabled      = false`), Check: resource.ComposeAggregateTestCheckFunc(
			is(name, "compared_with_before", "true"), is(name, "enabled", "false"), resource.TestCheckNoResourceAttr(name, "below"), resource.TestCheckNoResourceAttr(name, "which"))},
		resource.TestStep{ResourceName: name, ImportState: true, ImportStateVerify: true},
		resource.TestStep{Config: alert(`  evaluation_drop = 0.05`), Check: resource.ComposeAggregateTestCheckFunc(
			is(name, "evaluation_drop", "0.05"), resource.TestCheckNoResourceAttr(name, "measure"))},
	)
	if len(a.records) != 1 {
		t.Errorf("destroying deletes it: %v", a.records)
	}
}

func TestAWrongKeyIsSaidAsItIs(t *testing.T) {
	a := newAPI(t)
	run(t, resource.TestStep{Config: strings.Replace(a.config(agentOf), "made_up", "wrong", 1), ExpectError: regexp.MustCompile("This key is not valid")})
}
