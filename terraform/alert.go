package main

import (
	"context"
	"encoding/json"

	"github.com/hashicorp/terraform-plugin-framework-jsontypes/jsontypes"
	"github.com/hashicorp/terraform-plugin-framework-validators/float64validator"
	"github.com/hashicorp/terraform-plugin-framework-validators/int64validator"
	"github.com/hashicorp/terraform-plugin-framework-validators/listvalidator"
	"github.com/hashicorp/terraform-plugin-framework-validators/resourcevalidator"
	"github.com/hashicorp/terraform-plugin-framework-validators/stringvalidator"
	"github.com/hashicorp/terraform-plugin-framework/diag"
	"github.com/hashicorp/terraform-plugin-framework/path"
	"github.com/hashicorp/terraform-plugin-framework/resource"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/booldefault"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/planmodifier"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/stringplanmodifier"
	"github.com/hashicorp/terraform-plugin-framework/schema/validator"
	"github.com/hashicorp/terraform-plugin-framework/types"
)

type alertResource struct{ connected }

type alertModel struct {
	ID                 types.String         `tfsdk:"id"`
	Agent              types.String         `tfsdk:"agent"`
	Name               types.String         `tfsdk:"name"`
	Measure            types.String         `tfsdk:"measure"`
	Of                 types.String         `tfsdk:"of"`
	Which              jsontypes.Normalized `tfsdk:"which"`
	Above              types.Float64        `tfsdk:"above"`
	Below              types.Float64        `tfsdk:"below"`
	ComparedWithBefore types.Bool           `tfsdk:"compared_with_before"`
	WindowHours        types.Int64          `tfsdk:"window_hours"`
	EvaluationBelow    types.Float64        `tfsdk:"evaluation_below"`
	EvaluationDrop     types.Float64        `tfsdk:"evaluation_drop"`
	Channels           []channel            `tfsdk:"channels"`
	Enabled            types.Bool           `tfsdk:"enabled"`
	Says               types.String         `tfsdk:"says"`
}

type channel struct {
	Kind          types.String `tfsdk:"kind"`
	To            types.String `tfsdk:"to"`
	IntegrationID types.String `tfsdk:"integration_id"`
	WebhookID     types.String `tfsdk:"webhook_id"`
}

type alert struct {
	ID        string              `json:"id,omitempty"`
	Agent     *reference          `json:"agent,omitempty"`
	Name      string              `json:"name,omitempty"`
	Condition condition           `json:"condition"`
	Channels  []map[string]string `json:"channels"`
	Enabled   bool                `json:"enabled"`
	Says      string              `json:"says,omitempty"`
}

type condition struct {
	Kind        string   `json:"kind"`
	Measure     *measure `json:"measure,omitempty"`
	Is          string   `json:"is,omitempty"`
	Than        string   `json:"than,omitempty"`
	Threshold   float64  `json:"threshold"`
	WindowHours int64    `json:"window_hours,omitempty"`
}

type measure struct {
	Count string          `json:"count"`
	Of    string          `json:"of,omitempty"`
	Which json.RawMessage `json:"which,omitempty"`
}

func (r *alertResource) Metadata(_ context.Context, _ resource.MetadataRequest, res *resource.MetadataResponse) {
	res.TypeName = "caudals_alert"
}

func (r *alertResource) Schema(_ context.Context, _ resource.SchemaRequest, res *resource.SchemaResponse) {
	limit := []validator.Float64{float64validator.AtLeast(0)}
	share := []validator.Float64{float64validator.Between(0, 1)}
	res.Schema = schema.Schema{
		Description: "Tells somebody when a figure of an agent passes a limit.",
		Attributes: map[string]schema.Attribute{
			"id":                   schema.StringAttribute{Computed: true, PlanModifiers: []planmodifier.String{stringplanmodifier.UseStateForUnknown()}},
			"agent":                schema.StringAttribute{Required: true, Description: "The slug or the id of the agent.", PlanModifiers: []planmodifier.String{stringplanmodifier.RequiresReplace()}},
			"name":                 schema.StringAttribute{Optional: true, Computed: true, Description: "It is called after what it watches when you leave it out.", PlanModifiers: []planmodifier.String{stringplanmodifier.UseStateForUnknown()}},
			"measure":              schema.StringAttribute{Optional: true, Description: "What it counts in the conversations, such as pass_rate, conversations or cost. The words are in https://docs.caudals.com/api/production#count-anything."},
			"of":                   schema.StringAttribute{Optional: true, Description: "The key of the metric or the name of the step, for the measures that are about one."},
			"which":                schema.StringAttribute{Optional: true, CustomType: jsontypes.NormalizedType{}, Description: "Only some conversations, as JSON: jsonencode({ mood = \"unhappy\" })."},
			"above":                schema.Float64Attribute{Optional: true, Description: "It fires over this. A share goes from 0 to 1, a time is in seconds and a cost in dollars.", Validators: limit},
			"below":                schema.Float64Attribute{Optional: true, Description: "It fires under this.", Validators: limit},
			"compared_with_before": schema.BoolAttribute{Optional: true, Description: "The limit is how much the measure changed against the stretch before, as a share."},
			"window_hours":         schema.Int64Attribute{Optional: true, Description: "How many hours it looks at, from 1 to 720.", Validators: []validator.Int64{int64validator.Between(1, 720)}},
			"evaluation_below":     schema.Float64Attribute{Optional: true, Description: "Instead of a measure: an evaluation scores less than this share.", Validators: share},
			"evaluation_drop":      schema.Float64Attribute{Optional: true, Description: "Instead of a measure: an evaluation scores less than the one before, by this share or more.", Validators: share},
			"enabled":              schema.BoolAttribute{Optional: true, Computed: true, Default: booldefault.StaticBool(true)},
			"says":                 schema.StringAttribute{Computed: true, Description: "The condition in words."},
			"channels": schema.ListNestedAttribute{Required: true, Description: "Who it tells.", Validators: []validator.List{listvalidator.SizeBetween(1, 20)}, NestedObject: schema.NestedAttributeObject{Attributes: map[string]schema.Attribute{
				"kind":           schema.StringAttribute{Required: true, Description: "email, slack, integration, webhook or tide.", Validators: []validator.String{stringvalidator.OneOf("email", "slack", "integration", "webhook", "tide")}},
				"to":             schema.StringAttribute{Optional: true, Description: "The address, for an email."},
				"integration_id": schema.StringAttribute{Optional: true, Description: "For slack and integration."},
				"webhook_id":     schema.StringAttribute{Optional: true, Description: "For a webhook."},
			}}},
		},
	}
}

func (r *alertResource) ConfigValidators(context.Context) []resource.ConfigValidator {
	return []resource.ConfigValidator{
		resourcevalidator.ExactlyOneOf(path.MatchRoot("measure"), path.MatchRoot("evaluation_below"), path.MatchRoot("evaluation_drop")),
		resourcevalidator.ExactlyOneOf(path.MatchRoot("above"), path.MatchRoot("below"), path.MatchRoot("evaluation_below"), path.MatchRoot("evaluation_drop")),
		resourcevalidator.ExactlyOneOf(path.MatchRoot("window_hours"), path.MatchRoot("evaluation_below"), path.MatchRoot("evaluation_drop")),
	}
}

func (m alertModel) body() alert {
	out := alert{Name: m.Name.ValueString(), Enabled: m.Enabled.ValueBool(), Channels: []map[string]string{}}
	switch {
	case !m.EvaluationBelow.IsNull():
		out.Condition = condition{Kind: "score_below", Threshold: m.EvaluationBelow.ValueFloat64()}
	case !m.EvaluationDrop.IsNull():
		out.Condition = condition{Kind: "drop", Threshold: m.EvaluationDrop.ValueFloat64()}
	default:
		out.Condition = condition{Kind: "measure", Is: "under", Threshold: m.Below.ValueFloat64(), WindowHours: m.WindowHours.ValueInt64(), Measure: &measure{Count: m.Measure.ValueString(), Of: m.Of.ValueString()}}
		if !m.Above.IsNull() {
			out.Condition.Is, out.Condition.Threshold = "over", m.Above.ValueFloat64()
		}
		if m.ComparedWithBefore.ValueBool() {
			out.Condition.Than = "before"
		}
		if !m.Which.IsNull() {
			out.Condition.Measure.Which = json.RawMessage(m.Which.ValueString())
		}
	}
	for _, c := range m.Channels {
		one := map[string]string{"kind": c.Kind.ValueString()}
		for key, value := range map[string]types.String{"to": c.To, "integration_id": c.IntegrationID, "webhook_id": c.WebhookID} {
			if !value.IsNull() {
				one[key] = value.ValueString()
			}
		}
		out.Channels = append(out.Channels, one)
	}
	return out
}

func text(value string) types.String {
	if value == "" {
		return types.StringNull()
	}
	return types.StringValue(value)
}

// model is what the API says, written as the configuration before wrote it where both mean the same.
func (a alert) model(before alertModel) alertModel {
	now := alertModel{ID: types.StringValue(a.ID), Agent: before.Agent, Name: types.StringValue(a.Name), Enabled: types.BoolValue(a.Enabled), Says: types.StringValue(a.Says), Channels: []channel{}}
	if a.Agent != nil && before.Agent.ValueString() != a.Agent.ID {
		now.Agent = types.StringValue(a.Agent.Slug)
	}
	limit := types.Float64Value(a.Condition.Threshold)
	switch {
	case a.Condition.Kind == "score_below":
		now.EvaluationBelow = limit
	case a.Condition.Kind == "drop":
		now.EvaluationDrop = limit
	case a.Condition.Measure != nil:
		now.Measure, now.Of, now.WindowHours = text(a.Condition.Measure.Count), text(a.Condition.Measure.Of), types.Int64Value(a.Condition.WindowHours)
		if a.Condition.Is == "over" {
			now.Above = limit
		} else {
			now.Below = limit
		}
		if a.Condition.Than == "before" {
			now.ComparedWithBefore = types.BoolValue(true)
		} else if !before.ComparedWithBefore.ValueBool() {
			now.ComparedWithBefore = before.ComparedWithBefore // left out or false, which is the same
		}
		if which := string(a.Condition.Measure.Which); which != "" && which != "{}" {
			now.Which = jsontypes.NewNormalizedValue(which)
		} else if before.Which.ValueString() == "{}" {
			now.Which = before.Which
		}
	}
	for _, c := range a.Channels {
		now.Channels = append(now.Channels, channel{text(c["kind"]), text(c["to"]), text(c["integration_id"]), text(c["webhook_id"])})
	}
	return now
}

func (r *alertResource) save(ctx context.Context, method, path string, plan alertModel, all *diag.Diagnostics) (alertModel, bool) {
	var now alert
	if failed(all, "save the alert", r.api.Do(ctx, method, path, plan.body(), &now)) {
		return plan, false
	}
	return now.model(plan), true
}

func (r *alertResource) Create(ctx context.Context, req resource.CreateRequest, res *resource.CreateResponse) {
	var plan alertModel
	if res.Diagnostics.Append(req.Plan.Get(ctx, &plan)...); res.Diagnostics.HasError() {
		return
	}
	if made, ok := r.save(ctx, "POST", "/agents/"+segment(plan.Agent)+"/alerts", plan, &res.Diagnostics); ok {
		res.Diagnostics.Append(res.State.Set(ctx, made)...)
	}
}

func (r *alertResource) Read(ctx context.Context, req resource.ReadRequest, res *resource.ReadResponse) {
	var state alertModel
	if res.Diagnostics.Append(req.State.Get(ctx, &state)...); res.Diagnostics.HasError() {
		return
	}
	var now alert
	err := r.api.Get(ctx, "/alerts/"+segment(state.ID), &now)
	if gone(err) {
		res.State.RemoveResource(ctx)
		return
	}
	if !failed(&res.Diagnostics, "read the alert", err) {
		res.Diagnostics.Append(res.State.Set(ctx, now.model(state))...)
	}
}

func (r *alertResource) Update(ctx context.Context, req resource.UpdateRequest, res *resource.UpdateResponse) {
	var plan alertModel
	if res.Diagnostics.Append(req.Plan.Get(ctx, &plan)...); res.Diagnostics.HasError() {
		return
	}
	if now, ok := r.save(ctx, "PATCH", "/alerts/"+segment(plan.ID), plan, &res.Diagnostics); ok {
		res.Diagnostics.Append(res.State.Set(ctx, now)...)
	}
}

func (r *alertResource) Delete(ctx context.Context, req resource.DeleteRequest, res *resource.DeleteResponse) {
	var state alertModel
	if res.Diagnostics.Append(req.State.Get(ctx, &state)...); res.Diagnostics.HasError() {
		return
	}
	if err := r.api.Delete(ctx, "/alerts/"+segment(state.ID)); !gone(err) {
		failed(&res.Diagnostics, "delete the alert", err)
	}
}

// ImportState takes the id of the alert.
func (r *alertResource) ImportState(ctx context.Context, req resource.ImportStateRequest, res *resource.ImportStateResponse) {
	resource.ImportStatePassthroughID(ctx, path.Root("id"), req, res)
}
