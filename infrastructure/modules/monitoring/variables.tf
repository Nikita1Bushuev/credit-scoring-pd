variable "environment" {
  description = "Deployment environment name"
  type        = string
}

variable "folder_id" {
  description = "Yandex Cloud folder ID"
  type        = string
}

variable "log_retention_period" {
  description = "Retention period for Cloud Logging entries (e.g. 168h or 720h)"
  type        = string
  default     = "168h"
}
