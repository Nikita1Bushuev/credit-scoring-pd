locals {
  environment = "production"
}

provider "yandex" {
  cloud_id  = var.cloud_id
  folder_id = var.folder_id
  zone      = var.zone
}

module "network" {
  source = "../../modules/network"

  environment           = local.environment
  zone                  = var.zone
  subnet_cidr           = "10.20.0.0/24"
  allowed_ingress_cidrs = var.allowed_ingress_cidrs
}

module "storage" {
  source = "../../modules/storage"

  environment   = local.environment
  folder_id     = var.folder_id
  bucket_suffix = var.bucket_suffix
}

module "kubernetes" {
  source = "../../modules/kubernetes"

  environment       = local.environment
  folder_id         = var.folder_id
  zone              = var.zone
  network_id        = module.network.network_id
  subnet_id         = module.network.subnet_id
  security_group_id = module.network.security_group_id

  k8s_version     = "1.30"
  release_channel = "STABLE"
  cpu_cores       = 4
  cpu_memory      = 8
  cpu_min_nodes   = 2
  cpu_max_nodes   = 10
  cpu_preemptible = false
  gpu_max_nodes   = 2
}

module "monitoring" {
  source = "../../modules/monitoring"

  environment          = local.environment
  folder_id            = var.folder_id
  log_retention_period = "720h"
}

output "cluster_id" {
  description = "Production Managed Kubernetes cluster ID"
  value       = module.kubernetes.cluster_id
}

output "cluster_endpoint" {
  description = "Production Kubernetes API endpoint"
  value       = module.kubernetes.cluster_external_endpoint
}

output "dvc_bucket_name" {
  description = "Production Object Storage bucket for DVC"
  value       = module.storage.dvc_bucket_name
}

output "container_registry_id" {
  description = "Production Container Registry ID"
  value       = module.storage.container_registry_id
}

output "log_group_id" {
  description = "Production Cloud Logging group ID"
  value       = module.monitoring.log_group_id
}
