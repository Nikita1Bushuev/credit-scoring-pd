variable "environment" {
  description = "Deployment environment name (staging or production)"
  type        = string
}

variable "zone" {
  description = "Yandex Cloud availability zone"
  type        = string
  default     = "ru-central1-a"
}

variable "subnet_cidr" {
  description = "IPv4 CIDR block for the Kubernetes subnet"
  type        = string
  default     = "10.10.0.0/24"
}

variable "allowed_ingress_cidrs" {
  description = "CIDR blocks allowed to reach HTTP/HTTPS Ingress"
  type        = list(string)
  default     = ["0.0.0.0/0"]
}
