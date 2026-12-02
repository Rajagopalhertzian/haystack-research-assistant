variable "application_name" {
  description = "CodeDeploy application name"
  type        = string
}

variable "deployment_group_name" {
  description = "Deployment group name"
  type        = string
}

variable "service_role_arn" {
  description = "CodeDeploy service role ARN"
  type        = string
}

variable "deployment_config_name" {
  description = "Deployment config name"
  type        = string
}

variable "auto_rollback_configuration" {
  description = "Auto rollback configuration"
  type = object({
    enabled = bool
    events  = list(string)
  })
}

variable "load_balancer_info" {
  description = "Load balancer info for blue/green"
  type = object({
    target_group_blue  = string
    target_group_green = string
  })
}

variable "prod_listener_arn" {
  description = "Production listener ARN"
  type        = string
}

variable "ecs_service_name" {
  description = "ECS service name"
  type        = string
}

variable "ecs_cluster_name" {
  description = "ECS cluster name"
  type        = string
}

variable "alarm_arns" {
  description = "CloudWatch alarm ARNs"
  type        = list(string)
  default     = []
}