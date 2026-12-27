// The Terraform provider of Caudals.
package main

import (
	"context"
	"log"

	"github.com/hashicorp/terraform-plugin-framework/providerserver"
)

var version = "dev" // set when it is released

func main() {
	err := providerserver.Serve(context.Background(), New(version), providerserver.ServeOpts{Address: "registry.terraform.io/caudals/caudals"})
	if err != nil {
		log.Fatal(err)
	}
}
