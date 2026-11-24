---
title: API Errors and Rate Limits
slug: api-errors
doc_type: troubleshooting
applies_to_tiers: [pro, enterprise]
effective_date: 2026-01-01
version: 1
---

## API rate limits

Pro plans include 10,000 API calls per day and Enterprise plans include 100,000 API calls per day. Limits reset at midnight UTC. Requests above the limit receive HTTP 429 with a Retry-After header in seconds.

## Common error codes

| Code | Meaning | What to do |
|---|---|---|
| 401 | Missing or invalid API token | Create a new token under Settings > API and send it as a Bearer token |
| 403 | Token lacks permission for this workspace | Ask a workspace admin to grant the token the needed scope |
| 404 | Resource not found | Check the resource ID and that it belongs to the token's workspace |
| 429 | Rate limit exceeded | Wait for the Retry-After seconds, then retry with exponential backoff |
| 500 | Server error | Retry after a few seconds; if it continues, contact support with the request ID |

## Webhooks failing

Webhooks are retried up to 5 times over 24 hours with exponential backoff. A webhook endpoint must respond with a 2xx status within 10 seconds. Failed deliveries are listed under Settings > API > Webhook logs.

## Rotating API tokens

Tokens can be revoked at any time under Settings > API. Revoking a token takes effect within one minute.
