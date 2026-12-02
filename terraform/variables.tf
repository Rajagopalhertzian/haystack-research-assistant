# Terraform Variables for Haystack Research Assistant

variable "aws_region" {
  description = "AWS region for deployment"
  type        = string
  default     = "us-east-1"
}

variable "environment" {
  description = "Environment name (development, staging, production)"
  type        = string
  validation {
    condition     = contains(["development", "staging", "production"], var.environment)
    error_message = "Environment must be development, staging, or production."
  }
}

variable "project_name" {
  description = "Project name prefix for resources"
  type        = string
  default     = "haystack-research"
}

variable "vpc_cidr" {
  description = "CIDR block for VPC"
  type        = string
  default     = "10.0.0.0/16"
}

variable "availability_zones" {
  description = "Availability zones for subnets"
  type        = list(string)
  default     = ["us-east-1a", "us-east-1b", "us-east-1c"]
}

variable "private_subnet_cidrs" {
  description = "CIDR blocks for private subnets"
  type        = list(string)
  default     = ["10.0.1.0/24", "10.0.2.0/24", "10.0.3.0/24"]
}

variable "public_subnet_cidrs" {
  description = "CIDR blocks for public subnets"
  type        = list(string)
  default     = ["10.0.101.0/24", "10.0.102.0/24", "10.0.103.0/24"]
}

# Database
variable "db_name" {
  description = "Database name"
  type        = string
  default     = "haystack_research"
}

variable "db_username" {
  description = "Database username"
  type        = string
  default     = "haystack_admin"
}

variable "db_password" {
  description = "Database password (use SSM Parameter Store in production)"
  type        = string
  sensitive   = true
}

variable "rds_instance_class" {
  description = "RDS instance class"
  type        = string
  default     = "db.r6g.large"
}

variable "rds_allocated_storage" {
  description = "Initial allocated storage (GB)"
  type        = number
  default     = 100
}

variable "rds_max_allocated_storage" {
  description = "Maximum allocated storage (GB)"
  type        = number
  default     = 500
}

# Redis
variable "redis_node_type" {
  description = "ElastiCache node type"
  type        = string
  default     = "cache.r6g.large"
}

# Qdrant
variable "qdrant_cpu" {
  description = "Qdrant CPU units"
  type        = number
  default     = 1024
}

variable "qdrant_memory" {
  description = "Qdrant memory (MiB)"
  type        = number
  default     = 2048
}

variable "qdrant_storage_size" {
  description = "Qdrant storage size (GB)"
  type        = number
  default     = 50
}

# API Service
variable "api_cpu" {
  description = "API service CPU units"
  type        = number
  default     = 1024
}

variable "api_memory" {
  description = "API service memory (MiB)"
  type        = number
  default     = 2048
}

variable "api_desired_count" {
  description = "API service desired count"
  type        = number
  default     = 2
}

variable "api_max_capacity" {
  description = "API service max capacity"
  type        = number
  default     = 10
}

# Worker Service
variable "worker_cpu" {
  description = "Worker service CPU units"
  type        = number
  default     = 2048
}

variable "worker_memory" {
  description = "Worker service memory (MiB)"
  type        = number
  default     = 4096
}

variable "worker_desired_count" {
  description = "Worker service desired count"
  type        = number
  default     = 2
}

variable "worker_max_capacity" {
  description = "Worker service max capacity"
  type        = number
  default     = 10
}

# Scheduler Service
variable "scheduler_cpu" {
  description = "Scheduler service CPU units"
  type        = number
  default     = 256
}

variable "scheduler_memory" {
  description = "Scheduler service memory (MiB)"
  type        = number
  default     = 512
}

# External API Keys (use Secrets Manager in production)
variable "openai_api_key_arn" {
  description = "ARN of OpenAI API key in Secrets Manager"
  type        = string
  default     = ""
}

variable "anthropic_api_key_arn" {
  description = "ARN of Anthropic API key in Secrets Manager"
  type        = string
  default     = ""
}

variable "groq_api_key_arn" {
  description = "ARN of Groq API key in Secrets Manager"
  type        = string
  default     = ""
}

# Langfuse
variable "langfuse_public_key" {
  description = "Langfuse public key"
  type        = string
  default     = ""
}

variable "langfuse_secret_key" {
  description = "Langfuse secret key"
  type        = string
  default     = ""
  sensitive   = true
}

variable "langfuse_host" {
  description = "Langfuse host URL"
  type        = string
  default     = "https://cloud.langfuse.com"
}

# SSL Certificate
variable "acm_certificate_arn" {
  description = "ACM certificate ARN for custom domain"
  type        = string
  default     = ""
}

# Alerts
variable "alert_email" {
  description = "Email for CloudWatch alerts"
  type        = string
  default     = "admin@example.com"
}

# Environment-specific overrides
variable "environment_overrides" {
  description = "Environment-specific variable overrides"
  type        = map(any)
  default     = {}
}