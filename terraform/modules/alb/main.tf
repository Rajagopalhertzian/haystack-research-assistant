# Application Load Balancer Module

resource "aws_lb" "main" {
  name               = "${var.project_name}-${var.environment}-alb"
  internal           = false
  load_balancer_type = "application"
  security_groups    = var.security_group_ids
  subnets            = var.subnet_ids

  enable_deletion_protection = var.environment == "production"

  access_logs {
    bucket  = var.access_logs_bucket
    prefix  = "${var.project_name}-${var.environment}/alb"
    enabled = true
  }

  tags = {
    Name = "${var.project_name}-${var.environment}-alb"
  }
}

# Target Groups for Blue/Green
resource "aws_lb_target_group" "api_blue" {
  name        = "${var.target_groups.api_blue.name}"
  port        = var.target_groups.api_blue.port
  protocol    = var.target_groups.api_blue.protocol
  vpc_id      = var.vpc_id
  target_type = "ip"

  health_check {
    path                = var.target_groups.api_blue.health_check_path
    healthy_threshold   = 2
    unhealthy_threshold = 3
    timeout             = 10
    interval            = 30
  }

  tags = {
    Name = "${var.project_name}-${var.environment}-api-blue"
  }
}

resource "aws_lb_target_group" "api_green" {
  name        = "${var.target_groups.api_green.name}"
  port        = var.target_groups.api_green.port
  protocol    = var.target_groups.api_green.protocol
  vpc_id      = var.vpc_id
  target_type = "ip"

  health_check {
    path                = var.target_groups.api_green.health_check_path
    healthy_threshold   = 2
    unhealthy_threshold = 3
    timeout             = 10
    interval            = 30
  }

  tags = {
    Name = "${var.project_name}-${var.environment}-api-green"
  }
}

# Flower target group
resource "aws_lb_target_group" "flower" {
  name        = "flower"
  port        = 5555
  protocol    = "HTTP"
  vpc_id      = var.vpc_id
  target_type = "ip"

  health_check {
    path                = "/"
    healthy_threshold   = 2
    unhealthy_threshold = 3
    timeout             = 10
    interval            = 30
  }
}

# HTTPS Listener
resource "aws_lb_listener" "https" {
  load_balancer_arn = aws_lb.main.arn
  port              = 443
  protocol          = "HTTPS"
  certificate_arn   = var.certificate_arn

  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.api_blue.arn
  }
}

# HTTP Listener (redirect to HTTPS)
resource "aws_lb_listener" "http" {
  load_balancer_arn = aws_lb.main.arn
  port              = 80
  protocol          = "HTTP"

  default_action {
    type = "redirect"
    redirect {
      port        = "443"
      protocol    = "HTTPS"
      status_code = "HTTP_301"
    }
  }
}

# Listener Rules
resource "aws_lb_listener_rule" "api" {
  count = length(var.listener_rules)

  listener_arn = aws_lb_listener.https.arn
  priority     = var.listener_rules[count.index].priority

  action {
    type             = "forward"
    target_group_arn = var.listener_rules[count.index].target_group == "api_blue"
      ? aws_lb_target_group.api_blue.arn
      : aws_lb_target_group.api_green.arn
  }

  condition {
    path_pattern {
      values = [var.listener_rules[count.index].path_pattern]
    }
  }
}

# WAF Integration (optional)
resource "aws_wafv2_web_acl" "main" {
  count  = var.enable_waf ? 1 : 0
  name   = "${var.project_name}-${var.environment}-waf"
  scope  = "REGIONAL"

  default_action {
    allow {}
  }

  rule {
    name     = "AWSManagedRulesCommonRuleSet"
    priority = 1

    override_action {
      none {}
    }

    statement {
      managed_rule_group_statement {
        vendor_name = "AWS"
        name        = "AWSManagedRulesCommonRuleSet"
      }
    }

    visibility_config {
      cloudwatch_metrics_enabled = true
      metric_name                = "CommonRuleSet"
      sampled_requests_enabled   = true
    }
  }

  rule {
    name     = "AWSManagedRulesKnownBadInputsRuleSet"
    priority = 2

    override_action {
      none {}
    }

    statement {
      managed_rule_group_statement {
        vendor_name = "AWS"
        name        = "AWSManagedRulesKnownBadInputsRuleSet"
      }
    }

    visibility_config {
      cloudwatch_metrics_enabled = true
      metric_name                = "KnownBadInputsRuleSet"
      sampled_requests_enabled   = true
    }
  }

  visibility_config {
    cloudwatch_metrics_enabled = true
    metric_name                = "WebACL"
    sampled_requests_enabled   = true
  }
}

resource "aws_wafv2_web_acl_association" "main" {
  count          = var.enable_waf ? 1 : 0
  resource_arn   = aws_lb.main.arn
  web_acl_arn    = aws_wafv2_web_acl.main[0].arn
}

output "alb_dns_name" {
  value = aws_lb.main.dns_name
}

output "alb_arn" {
  value = aws_lb.main.arn
}

output "target_group_blue_arn" {
  value = aws_lb_target_group.api_blue.arn
}

output "target_group_green_arn" {
  value = aws_lb_target_group.api_green.arn
}

output "flower_target_group_arn" {
  value = aws_lb_target_group.flower.arn
}