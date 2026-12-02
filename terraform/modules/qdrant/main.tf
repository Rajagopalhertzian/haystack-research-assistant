# Qdrant Vector Database on ECS Fargate Module

resource "aws_ecs_task_definition" "qdrant" {
  family                   = "${var.project_name}-${var.environment}-qdrant"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = var.cpu
  memory                   = var.memory
  execution_role_arn       = aws_iam_role.ecs_execution_role.arn
  task_role_arn            = aws_iam_role.ecs_task_role.arn

  container_definitions = jsonencode([
    {
      name      = "qdrant"
      image     = "qdrant/qdrant:v1.8.0"
      cpu       = var.cpu
      memory    = var.memory
      portMappings = [
        { containerPort = 6333, protocol = "tcp" },
        { containerPort = 6334, protocol = "tcp" }
      ]
      environment = [
        { name = "QDRANT__SERVICE__HTTP_PORT", value = "6333" },
        { name = "QDRANT__SERVICE__GRPC_PORT", value = "6334" },
        { name = "QDRANT__STORAGE__STORAGE_PATH", value = "/qdrant/storage" },
      ]
      mountPoints = [
        { sourceVolume = "qdrant-storage", containerPath = "/qdrant/storage", readOnly = false }
      ]
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = "/ecs/${var.project_name}-${var.environment}/qdrant"
          "awslogs-region"        = data.aws_region.current.name
          "awslogs-stream-prefix" = "qdrant"
        }
      }
      healthCheck = {
        command  = ["CMD-SHELL", "curl -f http://localhost:6333/healthz || exit 1"]
        interval = 30
        timeout  = 10
        retries  = 3
        startPeriod = 60
      }
    }
  ])

  volume {
    name = "qdrant-storage"
    efsVolumeConfiguration {
      fileSystemId          = aws_efs_file_system.qdrant.id
      rootDirectory         = "/qdrant"
      transitEncryption     = "ENABLED"
      authorizationConfig {
        accessPointId = aws_efs_access_point.qdrant.id
        iam           = "ENABLED"
      }
    }
  }
}

resource "aws_ecs_service" "qdrant" {
  name            = "${var.project_name}-${var.environment}-qdrant"
  cluster         = var.cluster_id
  task_definition = aws_ecs_task_definition.qdrant.arn
  desired_count   = 1
  launch_type     = "FARGATE"

  network_configuration {
    subnets         = var.subnet_ids
    security_groups = var.security_group_ids
    assign_public_ip = false
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.qdrant.arn
    container_name   = "qdrant"
    container_port   = 6333
  }

  deployment_controller {
    type = "ECS"
  }

  deployment_maximum_percent         = 100
  deployment_minimum_healthy_percent = 0
}

resource "aws_lb_target_group" "qdrant" {
  name        = "${var.project_name}-${var.environment}-qdrant"
  port        = 6333
  protocol    = "HTTP"
  vpc_id      = var.vpc_id
  target_type = "ip"

  health_check {
    path                = "/healthz"
    healthy_threshold   = 2
    unhealthy_threshold = 3
    timeout             = 10
    interval            = 30
  }
}

resource "aws_efs_file_system" "qdrant" {
  creation_token = "${var.project_name}-${var.environment}-qdrant"

  encrypted = true

  lifecycle_policy {
    transition_to_ia = "AFTER_30_DAYS"
  }

  tags = {
    Name = "${var.project_name}-${var.environment}-qdrant"
  }
}

resource "aws_efs_mount_target" "qdrant" {
  count           = length(var.subnet_ids)
  file_system_id  = aws_efs_file_system.qdrant.id
  subnet_id       = var.subnet_ids[count.index]
  security_groups = [aws_security_group.efs.id]
}

resource "aws_security_group" "efs" {
  name        = "${var.project_name}-${var.environment}-qdrant-efs"
  description = "Security group for Qdrant EFS"
  vpc_id      = var.vpc_id

  ingress {
    from_port       = 2049
    to_port         = 2049
    protocol        = "tcp"
    security_groups = var.security_group_ids
    description     = "NFS from ECS tasks"
  }
}

resource "aws_efs_access_point" "qdrant" {
  file_system_id = aws_efs_file_system.qdrant.id

  posix_user {
    uid = 1000
    gid = 1000
  }

  root_directory {
    path = "/qdrant"
    creation_info {
      owner_uid = 1000
      owner_gid = 1000
      permissions = "755"
    }
  }
}

resource "aws_iam_role" "ecs_execution_role" {
  name = "${var.project_name}-${var.environment}-qdrant-execution-role"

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

resource "aws_iam_role_policy_attachment" "ecs_execution_role" {
  role       = aws_iam_role.ecs_execution_role.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

resource "aws_iam_role" "ecs_task_role" {
  name = "${var.project_name}-${var.environment}-qdrant-task-role"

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

resource "aws_cloudwatch_log_group" "qdrant" {
  name              = "/ecs/${var.project_name}-${var.environment}/qdrant"
  retention_in_days = 7
}

output "qdrant_url" {
  value = "http://${aws_lb_target_group.qdrant.arn_suffix}"
}