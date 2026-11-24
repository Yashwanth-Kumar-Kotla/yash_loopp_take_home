---
title: Troubleshooting Login Problems
slug: troubleshooting-login
doc_type: troubleshooting
applies_to_tiers: [free, pro, enterprise]
effective_date: 2026-01-01
version: 1
---

## Resetting a forgotten password

1. Go to the sign-in page and select "Forgot password".
2. Enter the account email address.
3. Open the reset email and select the link within 30 minutes.
4. Choose a new password with at least 12 characters.
5. Sign in with the new password.

If the reset email does not arrive within 5 minutes, check the spam folder and confirm the email address is spelled correctly.

## Locked out after too many attempts

After 10 failed sign-in attempts, the account is locked for 15 minutes. Wait 15 minutes, then reset the password if needed.

## Two-factor code not accepted

Make sure the phone's clock is set automatically, because authenticator codes depend on accurate time. If the authenticator app is lost, use one of the backup codes saved when 2FA was set up. Without backup codes, the account owner must contact support for a manual identity review.

## SSO sign-in errors

<!-- tiers: enterprise -->
If members see "SAML response invalid", the identity provider certificate has usually expired or the entity ID does not match. An organization admin should re-upload the IdP metadata under Admin > Security > SSO.
