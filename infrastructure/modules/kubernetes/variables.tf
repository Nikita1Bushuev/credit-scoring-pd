variable "environment" {
  description = "Deployment environment name"
  type        = string
}

variable "folder_id" {
  description = "Yandex Cloud folder ID"
  type        = string
}

variable "zone" {
  description = "Yandex Cloud availability zone"
  type        = string
}

variable "network_id" {
  description = "VPC network ID"
  type        = string
}

variable "subnet_id" {
  description = "Subnet ID for cluster master and worker nodes"
  type        = string
}

variable "security_group_id" {
  description = "Security group ID for cluster and nodes"
  type        = string
}

variable "k8s_version" {
  description = "Managed Kubernetes version"
  type        = string
  default     = "1.30"
}

variable "release_channel" {
  description = "Kubernetes release channel (RAPID, REGULAR, STABLE)"
  type        = string
  default     = "STABLE"
}

variable "cpu_cores" {
  description = "vCPU count per CPU worker node"
  type        = number
  default     = 4
}

variable "cpu_memory" {
  description = "RAM (GB) per CPU worker node"
  type        = number
  default     = 8
}

variable "cpu_min_nodes" {
  description = "Minimum number of CPU worker nodes"
  type        = number
  default     = 2
}

variable "cpu_max_nodes" {
  description = "Maximum number of CPU worker nodes"
  type        = number
  default     = 6
}

variable "cpu_preemptible" {
  description = "Use preemptible instances for CPU nodes (true for staging)"
  type        = bool
  default     = false
}

variable "gpu_max_nodes" {
  description = "Maximum number of GPU worker nodes for retraining jobs"
  type        = number
  default     = 2
}
