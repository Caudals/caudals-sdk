package main

import (
	"context"
	"errors"

	caudals "github.com/Caudals/caudals-sdk/go"
	"github.com/hashicorp/terraform-plugin-framework-validators/stringvalidator"
	"github.com/hashicorp/terraform-plugin-framework/path"
	"github.com/hashicorp/terraform-plugin-framework/resource"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/planmodifier"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/stringdefault"
	"github.com/hashicorp/terraform-plugin-framework/resource/schema/stringplanmodifier"
	"github.com/hashicorp/terraform-plugin-framework/schema/validator"
	"github.com/hashicorp/terraform-plugin-framework/types"
)

type agentResource struct{ connected }

type agentModel struct {
	ID          types.String `tfsdk:"id"`
	Slug        types.String `tfsdk:"slug"`
	Name        types.String `tfsdk:"name"`
	Description types.String `tfsdk:"description"`
	Channel     types.String `tfsdk:"channel"`
}

type agent struct {
	ID          string `json:"id,omitempty"`
	Slug        string `json:"slug,omitempty"`
	Name        string `json:"name"`
	Description string `json:"description"`
	Channel     string `json:"channel"`
	Status      string `json:"status,omitempty"`
}

func (r *agentResource) Metadata(_ context.Context, _ resource.MetadataRequest, res *resource.MetadataResponse) {
	res.TypeName = "caudals_agent"
}

func (r *agentResource) Schema(_ context.Context, _ resource.SchemaRequest, res *resource.SchemaResponse) {
	same := []planmodifier.String{stringplanmodifier.UseStateForUnknown()}
	res.Schema = schema.Schema{
		Description: "An agent. Destroying it archives it: it leaves the lists, and nothing of it is deleted.",
		Attributes: map[string]schema.Attribute{
			"id":          schema.StringAttribute{Computed: true, PlanModifiers: same},
			"slug":        schema.StringAttribute{Optional: true, Computed: true, Description: "What your code calls it. From the name when you leave it out. Changing it makes another agent.", PlanModifiers: []planmodifier.String{stringplanmodifier.UseStateForUnknown(), stringplanmodifier.RequiresReplaceIfConfigured()}},
			"name":        schema.StringAttribute{Required: true},
			"description": schema.StringAttribute{Optional: true, Computed: true, Default: stringdefault.StaticString("")},
			"channel":     schema.StringAttribute{Optional: true, Computed: true, Default: stringdefault.StaticString("chat"), Description: "chat, voice, api or internal.", Validators: []validator.String{stringvalidator.OneOf("chat", "voice", "api", "internal")}},
		},
	}
}

func (m agentModel) body() agent {
	return agent{Name: m.Name.ValueString(), Description: m.Description.ValueString(), Channel: m.Channel.ValueString()}
}

func (a agent) model() agentModel {
	return agentModel{types.StringValue(a.ID), types.StringValue(a.Slug), types.StringValue(a.Name), types.StringValue(a.Description), types.StringValue(a.Channel)}
}

func (r *agentResource) Create(ctx context.Context, req resource.CreateRequest, res *resource.CreateResponse) {
	var plan agentModel
	if res.Diagnostics.Append(req.Plan.Get(ctx, &plan)...); res.Diagnostics.HasError() {
		return
	}
	body := plan.body()
	body.Slug = plan.Slug.ValueString()
	var made agent
	err := r.api.Post(ctx, "/agents", body, &made)
	var problem *caudals.Error
	if errors.As(err, &problem) && problem.Status == 409 {
		// An archived agent keeps its slug: it is brought back with what the plan says.
		var old agent
		if r.api.Get(ctx, "/agents/"+segment(plan.Slug), &old) == nil && old.Status == "archived" {
			body.Slug, body.Status = "", "active"
			err = r.api.Patch(ctx, "/agents/"+old.ID, body, &made)
		}
	}
	if !failed(&res.Diagnostics, "make the agent", err) {
		res.Diagnostics.Append(res.State.Set(ctx, made.model())...)
	}
}

func (r *agentResource) Read(ctx context.Context, req resource.ReadRequest, res *resource.ReadResponse) {
	var state agentModel
	if res.Diagnostics.Append(req.State.Get(ctx, &state)...); res.Diagnostics.HasError() {
		return
	}
	var now agent
	err := r.api.Get(ctx, "/agents/"+segment(state.ID), &now)
	if gone(err) || now.Status == "archived" {
		res.State.RemoveResource(ctx)
		return
	}
	if !failed(&res.Diagnostics, "read the agent", err) {
		res.Diagnostics.Append(res.State.Set(ctx, now.model())...)
	}
}

func (r *agentResource) Update(ctx context.Context, req resource.UpdateRequest, res *resource.UpdateResponse) {
	var plan agentModel
	if res.Diagnostics.Append(req.Plan.Get(ctx, &plan)...); res.Diagnostics.HasError() {
		return
	}
	var now agent
	if !failed(&res.Diagnostics, "change the agent", r.api.Patch(ctx, "/agents/"+segment(plan.ID), plan.body(), &now)) {
		res.Diagnostics.Append(res.State.Set(ctx, now.model())...)
	}
}

func (r *agentResource) Delete(ctx context.Context, req resource.DeleteRequest, res *resource.DeleteResponse) {
	var state agentModel
	if res.Diagnostics.Append(req.State.Get(ctx, &state)...); res.Diagnostics.HasError() {
		return
	}
	if err := r.api.Delete(ctx, "/agents/"+segment(state.ID)); !gone(err) {
		failed(&res.Diagnostics, "archive the agent", err)
	}
}

// ImportState takes the slug or the id of the agent.
func (r *agentResource) ImportState(ctx context.Context, req resource.ImportStateRequest, res *resource.ImportStateResponse) {
	resource.ImportStatePassthroughID(ctx, path.Root("id"), req, res)
}
