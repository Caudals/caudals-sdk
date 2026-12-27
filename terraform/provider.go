package main

import (
	"context"
	"errors"
	"net/url"

	caudals "github.com/Caudals/caudals-sdk/go"
	"github.com/hashicorp/terraform-plugin-framework/datasource"
	"github.com/hashicorp/terraform-plugin-framework/diag"
	"github.com/hashicorp/terraform-plugin-framework/provider"
	"github.com/hashicorp/terraform-plugin-framework/provider/schema"
	"github.com/hashicorp/terraform-plugin-framework/resource"
	"github.com/hashicorp/terraform-plugin-framework/types"
)

type caudalsProvider struct{ version string }

// New makes the provider.
func New(version string) func() provider.Provider {
	return func() provider.Provider { return &caudalsProvider{version} }
}

func (p *caudalsProvider) Metadata(_ context.Context, _ provider.MetadataRequest, res *provider.MetadataResponse) {
	res.TypeName, res.Version = "caudals", p.version
}

func (p *caudalsProvider) Schema(_ context.Context, _ provider.SchemaRequest, res *provider.SchemaResponse) {
	res.Schema = schema.Schema{
		Description: "Agents, rules and alerts of Caudals, next to the rest of your infrastructure.",
		Attributes: map[string]schema.Attribute{
			"api_key":  schema.StringAttribute{Optional: true, Sensitive: true, Description: "A key with the scopes read and write. By default CAUDALS_API_KEY, then the one of `caudals login`."},
			"base_url": schema.StringAttribute{Optional: true, Description: "By default CAUDALS_BASE_URL, then https://api.caudals.com."},
		},
	}
}

func (p *caudalsProvider) Configure(ctx context.Context, req provider.ConfigureRequest, res *provider.ConfigureResponse) {
	var config struct {
		APIKey  types.String `tfsdk:"api_key"`
		BaseURL types.String `tfsdk:"base_url"`
	}
	res.Diagnostics.Append(req.Config.Get(ctx, &config)...)
	if !res.Diagnostics.HasError() {
		res.ResourceData = caudals.NewAPI(config.APIKey.ValueString(), config.BaseURL.ValueString())
	}
}

func (p *caudalsProvider) Resources(context.Context) []func() resource.Resource {
	return []func() resource.Resource{
		func() resource.Resource { return &agentResource{} },
		func() resource.Resource { return &ruleResource{} },
		func() resource.Resource { return &alertResource{} },
	}
}

func (p *caudalsProvider) DataSources(context.Context) []func() datasource.DataSource { return nil }

// connected is what every resource has: the API.
type connected struct{ api *caudals.API }

func (c *connected) Configure(_ context.Context, req resource.ConfigureRequest, _ *resource.ConfigureResponse) {
	c.api, _ = req.ProviderData.(*caudals.API)
}

func gone(err error) bool {
	var problem *caudals.Error
	return errors.As(err, &problem) && problem.Status == 404
}

// failed adds an error of the API to what Terraform shows.
func failed(all *diag.Diagnostics, doing string, err error) bool {
	if err != nil {
		all.AddError("Caudals could not "+doing, err.Error())
	}
	return err != nil
}

func segment(value types.String) string { return url.PathEscape(value.ValueString()) }

type reference struct {
	ID   string `json:"id"`
	Slug string `json:"slug"`
}
