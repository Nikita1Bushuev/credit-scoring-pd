terraform {
  required_providers {
    yandex = {
      source  = "yandex-cloud/yandex"
      version = ">= 0.120.0"
    }
  }
}

resource "yandex_logging_group" "this" {
  name             = "credit-scoring-logs-${var.environment}"
  description      = "Centralized log group for credit scoring API and ML jobs"
  folder_id        = var.folder_id
  retention_period = var.log_retention_period
}

resource "yandex_iam_service_account" "monitoring" {
  name        = "credit-scoring-monitoring-${var.environment}"
  description = "Service account for Prometheus metrics and log shipping"
}

resource "yandex_resourcemanager_folder_iam_member" "monitoring_editor" {
  folder_id = var.folder_id
  role      = "monitoring.editor"
  member    = "serviceAccount:${yandex_iam_service_account.monitoring.id}"
}

resource "yandex_resourcemanager_folder_iam_member" "logging_writer" {
  folder_id = var.folder_id
  role      = "logging.writer"
  member    = "serviceAccount:${yandex_iam_service_account.monitoring.id}"
}

resource "yandex_iam_service_account_api_key" "monitoring" {
  service_account_id = yandex_iam_service_account.monitoring.id
  description        = "API key for pushing metrics/logs from Kubernetes monitoring stack"
}

output "log_group_id" {
  description = "ID of the Yandex Cloud Logging group"
  value       = yandex_logging_group.this.id
}

output "monitoring_service_account_id" {
  description = "ID of the monitoring service account"
  value       = yandex_iam_service_account.monitoring.id
}
