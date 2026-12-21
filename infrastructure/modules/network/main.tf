terraform {
  required_providers {
    yandex = {
      source  = "yandex-cloud/yandex"
      version = ">= 0.120.0"
    }
  }
}

resource "yandex_vpc_network" "this" {
  name        = "credit-scoring-vpc-${var.environment}"
  description = "VPC network for credit scoring MLOps platform (${var.environment})"
}

resource "yandex_vpc_subnet" "this" {
  name           = "credit-scoring-subnet-${var.environment}"
  description    = "Primary subnet for Managed Kubernetes (${var.environment})"
  zone           = var.zone
  network_id     = yandex_vpc_network.this.id
  v4_cidr_blocks = [var.subnet_cidr]
}

resource "yandex_vpc_security_group" "k8s" {
  name        = "credit-scoring-k8s-sg-${var.environment}"
  description = "Security group restricting Kubernetes cluster traffic"
  network_id  = yandex_vpc_network.this.id

  ingress {
    protocol          = "ANY"
    description       = "Allow internal cluster communication between nodes and pods"
    predefined_target = "self_security_group"
    from_port         = 0
    to_port           = 65535
  }

  ingress {
    protocol          = "TCP"
    description       = "Allow Yandex Load Balancer health checks"
    predefined_target = "loadbalancer_healthchecks"
    from_port         = 0
    to_port           = 65535
  }

  ingress {
    protocol       = "TCP"
    description    = "Allow HTTPS traffic to Ingress and K8s API"
    v4_cidr_blocks = var.allowed_ingress_cidrs
    port           = 443
  }

  ingress {
    protocol       = "TCP"
    description    = "Allow HTTP traffic to Ingress (redirected to HTTPS)"
    v4_cidr_blocks = var.allowed_ingress_cidrs
    port           = 80
  }

  egress {
    protocol       = "ANY"
    description    = "Allow outbound internet access for image pulls and updates"
    v4_cidr_blocks = ["0.0.0.0/0"]
    from_port      = 0
    to_port        = 65535
  }
}

output "network_id" {
  description = "ID of the created VPC network"
  value       = yandex_vpc_network.this.id
}

output "subnet_id" {
  description = "ID of the created subnet"
  value       = yandex_vpc_subnet.this.id
}

output "security_group_id" {
  description = "ID of the Kubernetes security group"
  value       = yandex_vpc_security_group.k8s.id
}
