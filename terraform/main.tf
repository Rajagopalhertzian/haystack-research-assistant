# Haystack Research Assistant - Terraform Infrastructure
# Deploys to AWS ECS Fargate with Blue/Green deployment

terraform {
  required_version = ">= 1.5.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.0"
    }
    tls = {
      source  = "hashicorp/tls"
      version = "~> 4.0"
    }
  }

  backend "s3" {
    bucket         = "haystack-research-terraform-state"
    key            = "infrastructure/terraform.tfstate"
    region         = "us-east-1"
    encrypt        = true
    dynamodb_table = "terraform-locks"
  }
}

provider "aws" {
  region = var.aws_region

  default_tags {
    tags = {
      Project     = "haystack-research-assistant"
      Environment = var.environment
      ManagedBy   = "terraform"
    }
  }
}

# Random suffix for unique names
resource "random_id" "suffix" {
  byte_length = 4
}

# VPC Module
module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.0"

  name = "${var.project_name}-${var.environment}"
  cidr = var.vpc_cidr

  azs             = var.availability_zones
  private_subnets = var.private_subnet_cidrs
  public_subnets  = var.public_subnet_cidrs

  enable_nat_gateway     = true
  single_nat_gateway     = var.environment != "production"
  enable_dns_hostnames   = true
  enable_dns_support     = true

  tags = {
    Name = "${var.project_name}-${var.environment}-vpc"
  }
}

# Security Groups
module "security_groups" {
  source = "./modules/security-groups"

  vpc_id = module.vpc.vpc_id

  environment = var.environment
  project_name = var.project_name
}

# RDS PostgreSQL with pgvector
module "rds" {
  source = "./modules/rds"

  vpc_id             = module.vpc.vpc_id
  subnet_ids         = module.vpc.private_subnets
  security_group_ids = [module.security_groups.rds_sg_id]

  environment = var.environment
  project_name = var.project_name

  instance_class = var.rds_instance_class
  allocated_storage = var.rds_allocated_storage
  max_allocated_storage = var.rds_max_allocated_storage

  db_name  = var.db_name
  username = var.db_username
  password = var.db_password

  backup_retention_period = var.environment == "production" ? 30 : 7
  deletion_protection     = var.environment == "production"

  pgvector_enabled = true
}

# ElastiCache Redis
module "redis" {
  source = "./modules/redis"

  vpc_id             = module.vpc.vpc_id
  subnet_ids         = module.vpc.private_subnets
  security_group_ids = [module.security_groups.redis_sg_id]

  environment = var.environment
  project_name = var.project_name

  node_type = var.redis_node_type
  num_cache_nodes = var.environment == "production" ? 2 : 1
  automatic_failover_enabled = var.environment == "production"

  engine_version = "7.1"
}

# Qdrant Vector Database (on ECS Fargate)
module "qdrant" {
  source = "./modules/qdrant"

  vpc_id             = module.vpc.vpc_id
  subnet_ids         = module.vpc.private_subnets
  security_group_ids = [module.security_groups.qdrant_sg_id]

  environment = var.environment
  project_name = var.project_name

  cpu    = var.qdrant_cpu
  memory = var.qdrant_memory

  storage_size = var.qdrant_storage_size
}

# ECS Cluster
module "ecs" {
  source = "./modules/ecs"

  vpc_id             = module.vpc.vpc_id
  subnet_ids         = module.vpc.private_subnets
  security_group_ids = [module.security_groups.ecs_sg_id]

  environment = var.environment
  project_name = var.project_name

  # Service configurations
  api_service = {
    name            = "api"
    cpu             = var.api_cpu
    memory          = var.api_memory
    desired_count   = var.api_desired_count
    max_capacity    = var.api_max_capacity
    container_port  = 8000
    health_check_path = "/health"
    environment_variables = {
      DATABASE_URL     = module.rds.database_url
      REDIS_URL        = module.redis.redis_url
      QDRANT_URL       = module.qdrant.qdrant_url
      LANGFUSE_PUBLIC_KEY  = var.langfuse_public_key
      LANGFUSE_SECRET_KEY  = var.langfuse_secret_key
      LANGFUSE_HOST        = var.langfuse_host
    }
    secrets = [
      { name = "OPENAI_API_KEY", value_from = var.openai_api_key_arn },
      { name = "ANTHROPIC_API_KEY", value_from = var.anthropic_api_key_arn },
      { name = "GROQ_API_KEY", value_from = var.groq_api_key_arn },
    ]
  }

  worker_service = {
    name            = "worker"
    cpu             = var.worker_cpu
    memory          = var.worker_memory
    desired_count   = var.worker_desired_count
    max_capacity    = var.worker_max_capacity
    container_port  = 8000
    health_check_path = "/health"
    environment_variables = {
      DATABASE_URL     = module.rds.database_url
      REDIS_URL        = module.redis.redis_url
      QDRANT_URL       = module.qdrant.qdrant_url
    }
    secrets = [
      { name = "OPENAI_API_KEY", value_from = var.openai_api_key_arn },
      { name = "ANTHROPIC_API_KEY", value_from = var.anthropic_api_key_arn },
      { name = "GROQ_API_KEY", value_from = var.groq_api_key_arn },
    ]
  }

  scheduler_service = {
    name            = "scheduler"
    cpu             = var.scheduler_cpu
    memory          = var.scheduler_memory
    desired_count   = 1
    max_capacity    = 2
    container_port  = 8000
    health_check_path = "/health"
    environment_variables = {
      DATABASE_URL     = module.rds.database_url
      REDIS_URL        = module.redis.redis_url
    }
  }

  flower_service = {
    name            = "flower"
    cpu             = 256
    memory          = 512
    desired_count   = 1
    max_capacity    = 1
    container_port  = 5555
    health_check_path = "/"
    environment_variables = {
      REDIS_URL = module.redis.redis_url
    }
  }
}

# Application Load Balancer
module "alb" {
  source = "./modules/alb"

  vpc_id             = module.vpc.vpc_id
  subnet_ids         = module.vpc.public_subnets
  security_group_ids = [module.security_groups.alb_sg_id]

  environment = var.environment
  project_name = var.project_name

  # Target groups for blue/green
  target_groups = {
    api_blue = {
      name        = "api-blue"
      port        = 8000
      protocol    = "HTTP"
      health_check_path = "/health"
    }
    api_green = {
      name        = "api-green"
      port        = 8000
      protocol    = "HTTP"
      health_check_path = "/health"
    }
  }

  # Listener rules
  listener_rules = [
    {
      path_pattern = "/api/*"
      target_group = "api_blue"  # Default to blue
      priority     = 100
    },
    {
      path_pattern = "/health"
      target_group = "api_blue"
      priority     = 50
    },
    {
      path_pattern = "/metrics"
      target_group = "api_blue"
      priority     = 50
    },
  ]

  # SSL certificate
  certificate_arn = var.acm_certificate_arn

  # WAF
  enable_waf = var.environment == "production"
}

# CodeDeploy for Blue/Green
module "codedeploy" {
  source = "./modules/codedeploy"

  application_name = "${var.project_name}-${var.environment}"

  deployment_group_name = "api-deployment-group"

  service_role_arn = aws_iam_role.codedeploy_role.arn

  load_balancer_info = {
    target_group_blue = module.alb.target_group_blue_arn
    target_group_green = module.alb.target_group_green_arn
  }

  deployment_config_name = "CodeDeployDefault.ECSAllAtOnce"

  auto_rollback_configuration = {
    enabled = true
    events  = ["DEPLOYMENT_FAILURE", "DEPLOYMENT_STOP_ON_ALARM"]
  }
}

# IAM Role for CodeDeploy
resource "aws_iam_role" "codedeploy_role" {
  name = "${var.project_name}-${var.environment}-codedeploy-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = {
        Service = "codedeploy.amazonaws.com"
      }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "codedeploy_policy" {
  role       = aws_iam_role.codedeploy_role.name
  policy_arn = "arn:aws:iam::aws:policy/AWSCodeDeployRoleForECS"
}

# CloudWatch Log Groups
resource "aws_cloudwatch_log_group" "api" {
  name              = "/ecs/${var.project_name}-${var.environment}/api"
  retention_in_days = var.environment == "production" ? 30 : 7
}

resource "aws_cloudwatch_log_group" "worker" {
  name              = "/ecs/${var.project_name}-${var.environment}/worker"
  retention_in_days = var.environment == "production" ? 30 : 7
}

resource "aws_cloudwatch_log_group" "scheduler" {
  name              = "/ecs/${var.project_name}-${var.environment}/scheduler"
  retention_in_days = var.environment == "production" ? 30 : 7
}

resource "aws_cloudwatch_log_group" "flower" {
  name              = "/ecs/${var.project_name}-${var.environment}/flower"
  retention_in_days = 7
}

# CloudWatch Alarms
resource "aws_cloudwatch_metric_alarm" "api_high_cpu" {
  alarm_name          = "${var.project_name}-${var.environment}-api-high-cpu"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 2
  metric_name         = "CPUUtilization"
  namespace           = "AWS/ECS"
  period              = 60
  statistic           = "Average"
  threshold           = 80
  alarm_description   = "API service CPU utilization high"

  dimensions = {
    ClusterName = module.ecs.cluster_name
    ServiceName = "${var.project_name}-${var.environment}-api"
  }

  alarm_actions = [aws_sns_topic.alerts.arn]
}

resource "aws_cloudwatch_metric_alarm" "api_high_memory" {
  alarm_name          = "${var.project_name}-${var.environment}-api-high-memory"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 2
  metric_name         = "MemoryUtilization"
  namespace           = "AWS/ECS"
  period              = 60
  statistic           = "Average"
  threshold           = 85
  alarm_description   = "API service memory utilization high"

  dimensions = {
    ClusterName = module.ecs.cluster_name
    ServiceName = "${var.project_name}-${var.environment}-api"
  }

  alarm_actions = [aws_sns_topic.alerts.arn]
}

resource "aws_cloudwatch_metric_alarm" "rds_high_cpu" {
  alarm_name          = "${var.project_name}-${var.environment}-rds-high-cpu"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 3
  metric_name         = "CPUUtilization"
  namespace           = "AWS/RDS"
  period              = 60
  statistic           = "Average"
  threshold           = 80
  alarm_description   = "RDS CPU utilization high"

  dimensions = {
    DBInstanceIdentifier = module.rds.db_instance_identifier
  }

  alarm_actions = [aws_sns_topic.alerts.arn]
}

# SNS Topic for Alerts
resource "aws_sns_topic" "alerts" {
  name = "${var.project_name}-${var.environment}-alerts"
}

resource "aws_sns_topic_subscription" "email" {
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email"
  endpoint  = var.alert_email
}

# S3 Bucket for Artifacts
resource "aws_s3_bucket" "artifacts" {
  bucket = "${var.project_name}-${var.environment}-artifacts-${random_id.suffix.hex}"

  server_side_encryption_configuration {
    rule {
      apply_server_side_encryption_by_default {
        sse_algorithm = "AES256"
      }
    }
  }

  versioning {
    enabled = true
  }

  lifecycle_rule {
    enabled = true
    expiration {
      days = 90
    }
  }
}

# IAM Policies for ECS Tasks
resource "aws_iam_policy" "ecs_task_policy" {
  name = "${var.project_name}-${var.environment}-ecs-task-policy"

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "secretsmanager:GetSecretValue",
          "ssm:GetParameters",
        ]
        Resource = [
          var.openai_api_key_arn,
          var.anthropic_api_key_arn,
          var.groq_api_key_arn,
        ]
      },
      {
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
        ]
        Resource = "${aws_s3_bucket.artifacts.arn}/*"
      },
      {
        Effect = "Allow"
        Action = [
          "logs:CreateLogStream",
          "logs:PutLogEvents",
        ]
        Resource = [
          aws_cloudwatch_log_group.api.arn,
          aws_cloudwatch_log_group.worker.arn,
          aws_cloudwatch_log_group.scheduler.arn,
          aws_cloudwatch_log_group.flower.arn,
        ]
      },
    ]
  })
}

resource "aws_iam_role" "ecs_task_role" {
  name = "${var.project_name}-${var.environment}-ecs-task-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = {
        Service = "ecs-tasks.amazonaws.com"
      }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "ecs_task_policy_attach" {
  role       = aws_iam_role.ecs_task_role.name
  policy_arn = aws_iam_policy.ecs_task_policy.arn
}

# Outputs
output "vpc_id" {
  value = module.vpc.vpc_id
}

output "alb_dns_name" {
  value = module.alb.alb_dns_name
}

output "api_url" {
  value = "https://${module.alb.alb_dns_name}/api"
}

output "rds_endpoint" {
  value     = module.rds.db_endpoint
  sensitive = true
}

output "redis_endpoint" {
  value     = module.redis.redis_endpoint
  sensitive = true
}

output "qdrant_url" {
  value = module.qdrant.qdrant_url
}

output "ecs_cluster_name" {
  value = module.ecs.cluster_name
}

output "artifact_bucket" {
  value = aws_s3_bucket.artifacts.bucket
}