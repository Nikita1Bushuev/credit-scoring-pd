terraform {
  required_providers {
    yandex = {
      source  = "yandex-cloud/yandex"
      version = ">= 0.120.0"
    }
  }
}

resource "yandex_kms_symmetric_key" "storage" {
  name              = "credit-scoring-storage-kms-${var.environment}"
  description       = "KMS key for encrypting DVC and MLflow Object Storage artifacts"
  default_algorithm = "AES_256"
  rotation_period   = "8760h"
}

resource "yandex_iam_service_account" "storage" {
  name        = "credit-scoring-storage-sa-${var.environment}"
  description = "Service account for DVC and model artifact storage access"
}

resource "yandex_resourcemanager_folder_iam_member" "storage_editor" {
  folder_id = var.folder_id
  role      = "storage.editor"
  member    = "serviceAccount:${yandex_iam_service_account.storage.id}"
}

resource "yandex_resourcemanager_folder_iam_member" "storage_kms" {
  folder_id = var.folder_id
  role      = "kms.keys.encrypterDecrypter"
  member    = "serviceAccount:${yandex_iam_service_account.storage.id}"
}

resource "yandex_iam_service_account_static_access_key" "storage" {
  service_account_id = yandex_iam_service_account.storage.id
  description        = "Static S3 key for DVC remote storage"
}

resource "yandex_storage_bucket" "dvc_artifacts" {
  bucket     = "credit-scoring-dvc-${var.environment}-${var.bucket_suffix}"
  access_key = yandex_iam_service_account_static_access_key.storage.access_key
  secret_key = yandex_iam_service_account_static_access_key.storage.secret_key

  versioning {
    enabled = true
  }

  server_side_encryption_configuration {
    rule {
      apply_server_side_encryption_by_default {
        kms_master_key_id = yandex_kms_symmetric_key.storage.id
        sse_algorithm     = "aws:kms"
      }
    }
  }

  depends_on = [
    yandex_resourcemanager_folder_iam_member.storage_editor,
    yandex_resourcemanager_folder_iam_member.storage_kms,
  ]
}

resource "yandex_container_registry" "this" {
  name      = "credit-scoring-registry-${var.environment}"
  folder_id = var.folder_id
}

output "dvc_bucket_name" {
  description = "Name of the Object Storage bucket for DVC artifacts"
  value       = yandex_storage_bucket.dvc_artifacts.bucket
}

output "container_registry_id" {
  description = "ID of the Yandex Container Registry"
  value       = yandex_container_registry.this.id
}

output "storage_service_account_id" {
  description = "ID of the storage service account"
  value       = yandex_iam_service_account.storage.id
}
