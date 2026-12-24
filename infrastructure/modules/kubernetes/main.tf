terraform {
  required_providers {
    yandex = {
      source  = "yandex-cloud/yandex"
      version = ">= 0.120.0"
    }
  }
}

resource "yandex_iam_service_account" "cluster" {
  name        = "credit-scoring-k8s-cluster-${var.environment}"
  description = "Service account for Managed Kubernetes control plane"
}

resource "yandex_iam_service_account" "nodes" {
  name        = "credit-scoring-k8s-nodes-${var.environment}"
  description = "Service account for Managed Kubernetes worker nodes"
}

resource "yandex_resourcemanager_folder_iam_member" "cluster_agent" {
  folder_id = var.folder_id
  role      = "k8s.clusters.agent"
  member    = "serviceAccount:${yandex_iam_service_account.cluster.id}"
}

resource "yandex_resourcemanager_folder_iam_member" "vpc_admin" {
  folder_id = var.folder_id
  role      = "vpc.publicAdmin"
  member    = "serviceAccount:${yandex_iam_service_account.cluster.id}"
}

resource "yandex_resourcemanager_folder_iam_member" "lb_editor" {
  folder_id = var.folder_id
  role      = "load-balancer.editor"
  member    = "serviceAccount:${yandex_iam_service_account.cluster.id}"
}

resource "yandex_resourcemanager_folder_iam_member" "kms_user" {
  folder_id = var.folder_id
  role      = "kms.keys.encrypterDecrypter"
  member    = "serviceAccount:${yandex_iam_service_account.cluster.id}"
}

resource "yandex_resourcemanager_folder_iam_member" "nodes_puller" {
  folder_id = var.folder_id
  role      = "container-registry.images.puller"
  member    = "serviceAccount:${yandex_iam_service_account.nodes.id}"
}

resource "yandex_kms_symmetric_key" "k8s" {
  name              = "credit-scoring-k8s-kms-${var.environment}"
  description       = "KMS key for encrypting Kubernetes etcd secrets"
  default_algorithm = "AES_256"
  rotation_period   = "8760h"
}

resource "yandex_kubernetes_cluster" "this" {
  name                    = "credit-scoring-${var.environment}"
  description             = "Managed Kubernetes cluster for credit scoring inference and training"
  network_id              = var.network_id
  release_channel         = var.release_channel
  network_policy_provider = "CALICO"

  service_account_id      = yandex_iam_service_account.cluster.id
  node_service_account_id = yandex_iam_service_account.nodes.id

  kms_provider {
    key_id = yandex_kms_symmetric_key.k8s.id
  }

  master {
    version            = var.k8s_version
    public_ip          = true
    security_group_ids = [var.security_group_id]

    zonal {
      zone      = var.zone
      subnet_id = var.subnet_id
    }
  }

  depends_on = [
    yandex_resourcemanager_folder_iam_member.cluster_agent,
    yandex_resourcemanager_folder_iam_member.vpc_admin,
    yandex_resourcemanager_folder_iam_member.lb_editor,
    yandex_resourcemanager_folder_iam_member.kms_user,
    yandex_resourcemanager_folder_iam_member.nodes_puller,
  ]
}

resource "yandex_kubernetes_node_group" "cpu_nodes" {
  cluster_id  = yandex_kubernetes_cluster.this.id
  name        = "cpu-nodes-${var.environment}"
  description = "CPU node group for ONNX API online inference and monitoring"
  version     = var.k8s_version

  node_labels = {
    workload    = "inference"
    accelerator = "cpu"
    environment = var.environment
  }

  instance_template {
    platform_id = "standard-v3"

    network_interface {
      nat                = true
      subnet_ids         = [var.subnet_id]
      security_group_ids = [var.security_group_id]
    }

    resources {
      cores  = var.cpu_cores
      memory = var.cpu_memory
    }

    boot_disk {
      type = "network-ssd"
      size = 64
    }

    scheduling_policy {
      preemptible = var.cpu_preemptible
    }
  }

  scale_policy {
    auto_scale {
      min     = var.cpu_min_nodes
      max     = var.cpu_max_nodes
      initial = var.cpu_min_nodes
    }
  }

  allocation_policy {
    location {
      zone = var.zone
    }
  }
}

resource "yandex_kubernetes_node_group" "gpu_nodes" {
  cluster_id  = yandex_kubernetes_cluster.this.id
  name        = "gpu-nodes-${var.environment}"
  description = "Scale-to-zero GPU node group for PyTorch retraining and batch scoring"
  version     = var.k8s_version

  node_labels = {
    workload    = "training"
    accelerator = "gpu"
    environment = var.environment
  }

  node_taints = [
    "nvidia.com/gpu=present:NoSchedule",
  ]

  instance_template {
    platform_id = "gpu-standard-v2"

    network_interface {
      nat                = true
      subnet_ids         = [var.subnet_id]
      security_group_ids = [var.security_group_id]
    }

    resources {
      cores  = 8
      memory = 32
      gpus   = 1
    }

    boot_disk {
      type = "network-ssd"
      size = 100
    }

    scheduling_policy {
      preemptible = true
    }
  }

  scale_policy {
    auto_scale {
      min     = 0
      max     = var.gpu_max_nodes
      initial = 0
    }
  }

  allocation_policy {
    location {
      zone = var.zone
    }
  }
}

output "cluster_id" {
  description = "Managed Kubernetes cluster ID"
  value       = yandex_kubernetes_cluster.this.id
}

output "cluster_external_endpoint" {
  description = "Public IPv4 endpoint of the Kubernetes API server"
  value       = yandex_kubernetes_cluster.this.master[0].external_v4_endpoint
}

output "cpu_node_group_id" {
  description = "ID of the CPU node group"
  value       = yandex_kubernetes_node_group.cpu_nodes.id
}

output "gpu_node_group_id" {
  description = "ID of the GPU node group"
  value       = yandex_kubernetes_node_group.gpu_nodes.id
}
