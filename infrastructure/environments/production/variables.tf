variable "cloud_id" {
  description = "Yandex Cloud ID"
  type        = string
}

variable "folder_id" {
  description = "Yandex Cloud Folder ID for production"
  type        = string
}

variable "zone" {
  description = "Yandex Cloud availability zone"
  type        = string
  default     = "ru-central1-a"
}

variable "bucket_suffix" {
  description = "Globally unique suffix for DVC Object Storage bucket"
  type        = string
}

variable "allowed_ingress_cidrs" {
  description = "CIDR ranges allowed to access production Ingress"
  type        = list(string)
  default     = ["10.0.0.0/8"]
}
