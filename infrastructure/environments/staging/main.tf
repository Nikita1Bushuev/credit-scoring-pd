locals {
  environment = "staging"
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
  subnet_cidr           = "10.10.0.0/24"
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
  release_channel = "REGULAR"
  cpu_cores       = 2
  cpu_memory      = 4
  cpu_min_nodes   = 1
  cpu_max_nodes   = 3
  cpu_preemptible = true
  gpu_max_nodes   = 1
}

module "monitoring" {
  source = "../../modules/monitoring"

  environment          = local.environment
  folder_id            = var.folder_id
  log_retention_period = "168h"
}

output "cluster_id" {
  description = "Staging Managed Kubernetes cluster ID"
  value       = module.kubernetes.cluster_id
}

output "cluster_endpoint" {
  description = "Staging Kubernetes API endpoint"
  value       = module.kubernetes.cluster_external_endpoint
}

output "dvc_bucket_name" {
  description = "Staging Object Storage bucket for DVC"
  value       = module.storage.dvc_bucket_name
}

output "container_registry_id" {
  description = "Staging Container Registry ID"
  value       = module.storage.container_registry_id
}

output "log_group_id" {
  description = "Staging Cloud Logging group ID"
  value       = module.monitoring.log_group_id
}
