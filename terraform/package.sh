#!/bin/sh
# Builds the zips of a release in dist/, with the names that Terraform looks for.
set -eu
version=$1
rm -rf dist && mkdir dist
for target in darwin_amd64 darwin_arm64 linux_amd64 linux_arm64 windows_amd64; do
  name=terraform-provider-caudals_v$version
  case $target in windows_*) name=$name.exe ;; esac
  CGO_ENABLED=0 GOOS=${target%_*} GOARCH=${target#*_} go build -trimpath -ldflags "-s -w -X main.version=$version" -o "dist/$name" .
  (cd dist && zip -q "terraform-provider-caudals_${version}_$target.zip" "$name" && rm "$name")
done
cd dist && shasum -a 256 *.zip > "terraform-provider-caudals_${version}_SHA256SUMS"
