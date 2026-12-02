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

variable "api_image" {
  description = "API Docker image"
  type        = string
}

variable "worker_image" {
  description = "Worker Docker image"
  type        = string
}

variable "scheduler_image" {
  description = "Scheduler Docker image"
  type        = string
}

variable "flower_image" {
  description = "Flower Docker image"
  type        = string
}

variable "alb_target_group_blue_arn" {
  description = "ALB target group blue ARN"
  type        = string
}

variable "flower_target_group_arn" {
  description = "Flower target group ARN"
  type        = string
}

# Service configurations
variable "api_service" {
  description = "API service configuration"
  type = object({
    name             = string
    cpu              = number
    memory           = number
    desired_count    = number
    max_capacity     = number
    container_port   = number
    health_check_path = string
    environment_variables = map(string)
    secrets = list(object({
      name       = string
      value_from = string
    }))
  })
}

variable "worker_service" {
  description = "Worker service configuration"
  type = object({
    name             = string
    cpu              = number
    memory           = number
    desired_count    = number
    max_capacity     = number
    container_port   = number
    health_check_path = string
    environment_variables = map(string)
    secrets = list(object({
      name       = string
      value_from = string
    }))
  })
}

variable "scheduler_service" {
  description = "Scheduler service configuration"
  type = object({
    name             = string
    cpu              = number
    memory           = number
    desired_count    = number
    max_capacity     = number
    container_port   = number
    health_check_path = string
    environment_variables = map(string)
    secrets = list(object({
      name       = string
      value_from = string
    }))
  })
}

variable "flower_service" {
  description = "Flower service configuration"
  type = object({
    name             = string
    cpu              = number
    memory           = number
    desired_count    = number
    max_capacity     = number
    container_port   = number
    health_check_path = string
    environment_variables = map(string)
    secrets = list(object({
      name       = string
      value_from = string
    }))
  })
}