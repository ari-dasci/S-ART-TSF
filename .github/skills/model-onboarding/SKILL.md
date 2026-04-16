---
name: model-onboarding
description: "Bootstrap a new Transformer model contribution from paper references with repository-aligned structure, task checklist, and artifact templates. Use for first-pass setup before full implementation."
argument-hint: "Model name, paper URL, reference repository URL"
---
# Model Onboarding Skill

## When To Use
- You are starting a brand-new model integration.
- You want a repeatable setup that matches repository conventions.
- You need a checklist before implementation begins.

## Procedure
1. Capture model scope and expected tensor contracts.
2. Create target file map under src/models/<model_name>/.
3. Prepare test, notebook, and README tasks from templates.
4. Confirm constraints before coding starts.

## Resources
- [Onboarding Checklist](./assets/onboarding_checklist.md)
- [Model Scaffold Template](./assets/model_scaffold_template.md)
