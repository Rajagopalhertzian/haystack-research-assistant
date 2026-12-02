# ElastiCache Redis Module

resource "aws_elasticache_subnet_group" "main" {
  name       = "${var.project_name}-${var.environment}-redis-subnet"
  subnet_ids = var.subnet_ids
}

resource "aws_elasticache_replication_group" "main" {
  replication_group_id       = "${var.project_name}-${var.environment}-redis"
  replication_group_description = "Redis for ${var.project_name} ${var.environment}"

  engine               = "redis"
  engine_version       = var.engine_version
  node_type            = var.node_type
  number_cache_clusters = var.num_cache_nodes

  automatic_failover_enabled = var.automatic_failover_enabled
  multi_az_enabled          = var.automatic_failover_enabled

  subnet_group_name  = aws_elasticache_subnet_group.main.name
  security_group_ids = var.security_group_ids

  at_rest_encryption_enabled = true
  transit_encryption_enabled = true
  auth_token_enabled        = true
  auth_token                = var.auth_token

  snapshot_retention_limit = var.environment == "production" ? 7 : 1
  snapshot_window          = "03:00-04:00"

  log_delivery_configuration {
    destination_type = "cloudwatch-logs"
    destination_details {
      cloudwatch_logs {
        log_group = "/aws/elasticache/${var.project_name}-${var.environment}-redis"
      }
    }
    log_format = "json"
    log_type   = "slow-log"
  }

  tags = {
    Name = "${var.project_name}-${var.environment}-redis"
  }
}

output "redis_url" {
  value     = "rediss://:${var.auth_token}@${aws_elasticache_replication_group.main.primary_endpoint_address}:${aws_elasticache_replication_group.main.primary_endpoint_port}/0"
  sensitive = true
}

output "redis_endpoint" {
  value     = "${aws_elasticache_replication_group.main.primary_endpoint_address}:${aws_elasticache_replication_group.main.primary_endpoint_port}"
  sensitive = true
}