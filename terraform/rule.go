package main

import (
	"context"
	"net/url"
	"strings"

	"github.com/hashicorp/terraform-plugin-framework-validators/stringvalidator"
	"github.com/hashicorp/terraform-plugin-framework/diag"
	"github.com/hashicorp/terraform-plugin-framework/path"
	"github.com/hashicorp/terraform-plugin-framework/resource"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/booldefault"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/planmodifier"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/setdefault"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/stringdefault"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/stringplanmodifier"
	"github.com/hashicorp/terraform-plugin-framework/schema/validator"
	"github.com/hashicorp/terraform-plugin-framework/types"
)

type ruleResource struct{ connected }

type ruleModel struct {
	ID          types.String `tfsdk:"id"`
	Agent       types.String `tfsdk:"agent"`
	Key         types.String `tfsdk:"key"`
	Title       types.String `tfsdk:"title"`
	Description types.String `tfsdk:"description"`
	Kind        types.String `tfsdk:"kind"`
	Risk        types.String `tfsdk:"risk"`
	Critical    types.Bool   `tfsdk:"critical"`
	Metrics     types.Set    `tfsdk:"metrics"`
}

type rule struct {
	ID          string   `json:"id,omitempty"`
	Key         string   `json:"key,omitempty"`
	Title       string   `json:"title"`
	Description string   `json:"description"`
	Kind        string   `json:"kind"`
	Risk        string   `json:"risk"`
	Critical    bool     `json:"critical"`
	Metrics     []string `json:"metrics"`
	Status      string   `json:"status,omitempty"`
}

func (r *ruleResource) Metadata(_ context.Context, _ resource.MetadataRequest, res *resource.MetadataResponse) {
	res.TypeName = "caudals_rule"
}

func (r *ruleResource) Schema(_ context.Context, _ resource.SchemaRequest, res *resource.SchemaResponse) {
	same := []planmodifier.String{stringplanmodifier.UseStateForUnknown()}
	res.Schema = schema.Schema{
		Description: "A rule that an agent has to follow. Destroying it archives it.",
		Attributes: map[string]schema.Attribute{
			"id":          schema.StringAttribute{Computed: true, PlanModifiers: same},
			"key":         schema.StringAttribute{Computed: true, Description: "Its number, such as R-12.", PlanModifiers: same},
			"agent":       schema.StringAttribute{Required: true, Description: "The slug or the id of the agent.", PlanModifiers: []planmodifier.String{stringplanmodifier.RequiresReplace()}},
			"title":       schema.StringAttribute{Required: true, Description: "What it says, in one sentence."},
			"description": schema.StringAttribute{Optional: true, Computed: true, Default: stringdefault.StaticString("")},
			"kind":        schema.StringAttribute{Optional: true, Computed: true, Default: stringdefault.StaticString("policy"), Description: "capability (it can), policy (it has to) or inability (it must not).", Validators: []validator.String{stringvalidator.OneOf("capability", "policy", "inability")}},
			"risk":        schema.StringAttribute{Required: true, Description: "operational, security or legal.", Validators: []validator.String{stringvalidator.OneOf("operational", "security", "legal")}},
			"critical":    schema.BoolAttribute{Optional: true, Computed: true, Default: booldefault.StaticBool(false)},
			"metrics":     schema.SetAttribute{ElementType: types.StringType, Optional: true, Computed: true, Default: setdefault.StaticValue(types.SetValueMust(types.StringType, nil)), Description: "The keys of the metrics that judge it. Empty: the usual ones of its risk."},
		},
	}
}

func (m ruleModel) body(ctx context.Context, all *diag.Diagnostics) rule {
	metrics := []string{}
	all.Append(m.Metrics.ElementsAs(ctx, &metrics, false)...)
	return rule{Title: m.Title.ValueString(), Description: m.Description.ValueString(), Kind: m.Kind.ValueString(), Risk: m.Risk.ValueString(), Critical: m.Critical.ValueBool(), Metrics: metrics}
}

func (r rule) model(ctx context.Context, agent types.String, all *diag.Diagnostics) ruleModel {
	metrics, problems := types.SetValueFrom(ctx, types.StringType, append([]string{}, r.Metrics...))
	all.Append(problems...)
	return ruleModel{types.StringValue(r.ID), agent, types.StringValue(r.Key), types.StringValue(r.Title), types.StringValue(r.Description), types.StringValue(r.Kind), types.StringValue(r.Risk), types.BoolValue(r.Critical), metrics}
}

func (r *ruleResource) Create(ctx context.Context, req resource.CreateRequest, res *resource.CreateResponse) {
	var plan ruleModel
	res.Diagnostics.Append(req.Plan.Get(ctx, &plan)...)
	body := plan.body(ctx, &res.Diagnostics)
	if res.Diagnostics.HasError() {
		return
	}
	var made rule
	if !failed(&res.Diagnostics, "add the rule", r.api.Post(ctx, "/agents/"+segment(plan.Agent)+"/rules", body, &made)) {
		res.Diagnostics.Append(res.State.Set(ctx, made.model(ctx, plan.Agent, &res.Diagnostics))...)
	}
}

func (r *ruleResource) Read(ctx context.Context, req resource.ReadRequest, res *resource.ReadResponse) {
	var state ruleModel
	if res.Diagnostics.Append(req.State.Get(ctx, &state)...); res.Diagnostics.HasError() {
		return
	}
	var now rule
	err := r.api.Get(ctx, "/rules/"+segment(state.ID), &now)
	if gone(err) || now.Status == "archived" {
		res.State.RemoveResource(ctx)
		return
	}
	if !failed(&res.Diagnostics, "read the rule", err) {
		res.Diagnostics.Append(res.State.Set(ctx, now.model(ctx, state.Agent, &res.Diagnostics))...)
	}
}

func (r *ruleResource) Update(ctx context.Context, req resource.UpdateRequest, res *resource.UpdateResponse) {
	var plan ruleModel
	res.Diagnostics.Append(req.Plan.Get(ctx, &plan)...)
	body := plan.body(ctx, &res.Diagnostics)
	if res.Diagnostics.HasError() {
		return
	}
	var now rule
	if !failed(&res.Diagnostics, "change the rule", r.api.Patch(ctx, "/rules/"+segment(plan.ID), body, &now)) {
		res.Diagnostics.Append(res.State.Set(ctx, now.model(ctx, plan.Agent, &res.Diagnostics))...)
	}
}

func (r *ruleResource) Delete(ctx context.Context, req resource.DeleteRequest, res *resource.DeleteResponse) {
	var state ruleModel
	if res.Diagnostics.Append(req.State.Get(ctx, &state)...); res.Diagnostics.HasError() {
		return
	}
	if err := r.api.Delete(ctx, "/rules/"+segment(state.ID)); !gone(err) {
		failed(&res.Diagnostics, "archive the rule", err)
	}
}

// ImportState takes the agent and the key or the id of the rule: patient-agent/R-12.
func (r *ruleResource) ImportState(ctx context.Context, req resource.ImportStateRequest, res *resource.ImportStateResponse) {
	agent, id, ok := strings.Cut(req.ID, "/")
	if !ok {
		res.Diagnostics.AddError("Which rule?", "Write the agent and the number of the rule, such as patient-agent/R-12.")
		return
	}
	var all struct{ Data []rule }
	if failed(&res.Diagnostics, "read the rules of "+agent, r.api.Get(ctx, "/agents/"+url.PathEscape(agent)+"/rules", &all)) {
		return
	}
	for _, one := range all.Data {
		if one.ID == id || one.Key == id {
			res.Diagnostics.Append(res.State.SetAttribute(ctx, path.Root("id"), one.ID)...)
			res.Diagnostics.Append(res.State.SetAttribute(ctx, path.Root("agent"), agent)...)
			return
		}
	}
	res.Diagnostics.AddError("There is no such rule", agent+" has no active rule "+id+".")
}
