variable "vpc_id" {
  description = "VPC ID"
  type        = string
}

variable "subnet_ids" {
  description = "Public subnet IDs"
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

variable "target_groups" {
  description = "Target group configurations"
  type = object({
    api_blue = object({
      name               = string
      port               = number
      protocol           = string
      health_check_path  = string
    })
    api_green = object({
      name               = string
      port               = number
      protocol           = string
      health_check_path  = string
    })
  })
}

variable "listener_rules" {
  description = "Listener rules"
  type = list(object({
    path_pattern = string
    target_group = string
    priority     = number
  }))
}

variable "certificate_arn" {
  description = "ACM certificate ARN"
  type        = string
}

variable "enable_waf" {
  description = "Enable WAF"
  type        = bool
  default     = false
}

variable "access_logs_bucket" {
  description = "S3 bucket for access logs"
  type        = string
  default     = ""
}