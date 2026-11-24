---
title: Account Security and Access
slug: account-security
doc_type: policy
applies_to_tiers: [free, pro, enterprise]
effective_date: 2026-01-01
version: 2
---

## Identity verification for support

Before support discusses account details, makes changes or issues refunds, we verify the customer's identity using the account email address and the 4-digit support PIN shown under Settings > Security. After three failed attempts, verification is locked for the session and the request is escalated to a human agent.

## Two-factor authentication

All plans can turn on two-factor authentication (2FA) under Settings > Security using an authenticator app. Enterprise admins can require 2FA for every member of the organization.

## Single sign-on (SSO)

<!-- tiers: enterprise -->
Enterprise workspaces can connect SAML 2.0 single sign-on with Okta, Microsoft Entra ID, Google Workspace or OneLogin. SSO is configured by an organization admin under Admin > Security > SSO. Once SSO enforcement is on, members must sign in through the identity provider and password login is disabled.

## Account changes support can make

After verification, support can update the account phone number, mailing address and notification preference (email or SMS). Changes to the account email, owner or payment method must be made by the customer in Settings for security reasons.

## Suspicious activity

If a customer reports a login they do not recognize, support recommends resetting the password and turning on 2FA immediately, and escalates the report to the security team.
