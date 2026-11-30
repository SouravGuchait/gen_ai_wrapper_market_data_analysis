# Validation Rule Guide

## What a validation rule is

You own one validation configuration for daily market bars and one for tick trades. A configuration is a set of quality checks you want on that kind of data. Each configuration keeps a history of versions so you can see what was reviewed.

These rules describe quality checks. They are not applied automatically when a file is ingested. Built-in ingestion checks still run on their own.

## Drafts

You start with a draft written in plain language, for example: high must be at least low, and volume must be positive. An open draft can be edited in place. The draft is yours; other users cannot see or change it.

## Review

A pending version can be approved or rejected by you as the owner. Approval makes that version the current approved rule. An approved version cannot be edited. Rejection records that the version was not accepted.

If you are not satisfied after a review, you can revise the description. The current version returns to draft. Earlier reviewed, rejected, failed, or approved versions are kept, and a new draft becomes current so the rule can be reviewed again.

## What these rules do not do

They do not call an AI service. They do not execute the description as code. They do not replace the built-in checks that already run during file ingestion.
