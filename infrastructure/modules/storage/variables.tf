variable "environment" {
  description = "Deployment environment name"
  type        = string
}

variable "folder_id" {
  description = "Yandex Cloud folder ID"
  type        = string
}

variable "bucket_suffix" {
  description = "Unique suffix for globally unique Object Storage bucket name"
  type        = string
}
