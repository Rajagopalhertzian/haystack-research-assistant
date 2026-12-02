variable "vpc_id" {
  description = "VPC ID"
  type        = string
}

variable "subnet_ids" {
  description = "Private subnet IDs"
  type        = list(string)
}

variable "security_group_ids" {
  description = "Security group IDs"
  type        = list(string)
}

variable "project_name" {
  description = "Project name"
  type        = string
}

variable "environment" {
  description = "Environment name"
  type        = string
}

variable "node_type" {
  description = "ElastiCache node type"
  type        = string
}

variable "num_cache_nodes" {
  description = "Number of cache nodes"
  type        = number
}

variable "automatic_failover_enabled" {
  description = "Enable automatic failover"
  type        = bool
}

variable "engine_version" {
  description = "Redis engine version"
  type        = string
}

variable "auth_token" {
  description = "Redis auth token"
  type        = string
  sensitive   = true
}