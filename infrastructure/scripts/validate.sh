#!/usr/bin/env sh
set -eu

echo "Checking Terraform formatting"
terraform fmt -check -recursive /workspace

for env in staging production; do
  echo "Validating environment: ${env}"
  cd "/workspace/environments/${env}"
  terraform init -backend=false -input=false
  terraform validate
done

echo "All Terraform configurations are valid!"
