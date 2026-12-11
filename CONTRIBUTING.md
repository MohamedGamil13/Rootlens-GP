# Contributing to RootLens-GP

Thank you for contributing to RootLens!

All team members must follow these guidelines to maintain code quality, consistency, and a clean development workflow.

## 1. Branching Strategy

- Never work directly on `main`.
- Create a separate branch for every feature, bug fix, or documentation update.
- Use the following naming conventions:

| Type | Prefix | Example |
|---|---|---|
| Feature | `feature/` | `feature/log-ingestion` |
| Bug Fix | `fix/` | `fix/auth-validation` |
| Refactoring | `refactor/` | `refactor/database-layer` |
| Documentation | `docs/` | `docs/api-documentation` |

## 2. Commit Messages

Use clear and meaningful commit messages.

Follow Conventional Commits:

- `feat:` New functionality
- `fix:` Bug fixes
- `refactor:` Code restructuring
- `docs:` Documentation changes
- `test:` Adding or updating tests
- `chore:` Maintenance tasks

Examples:
- `feat: add log ingestion endpoint`
- `fix: handle invalid authentication token`
- `docs: update API documentation`

## 3. Pull Request Policy

- Every change must be submitted through a Pull Request.
- Direct changes to `main` are not allowed.
- Every PR must include a clear and complete description.
- Every PR requires at least two human approvals.
- CodeRabbit review must be completed.
- All review conversations must be resolved before merging.
- New commits after approval may require re-approval.

## 4. Code Quality

- Follow the agreed project architecture.
- Write clean, readable, maintainable code.
- Avoid unnecessary complexity and duplicated logic.
- Handle errors appropriately.
- Never commit API keys, passwords, or sensitive credentials.
- Add or update tests when introducing new functionality.
- Update documentation when necessary.

## 5. Pull Request Responsibilities

**PR Author:**
- Explain what was changed and why.
- Test changes before requesting review.
- Address review feedback.
- Keep PRs focused on a single task.

**Reviewers:**
- Review functionality and code quality.
- Check for bugs, security issues, and edge cases.
- Provide constructive and actionable feedback.
- Approve only after reviewing the actual changes.

## 6. General Rules

- Keep your branch updated with the latest `main`.
- Do not include unrelated changes in a PR.
- Do not merge your own PR.
- Communicate significant architectural changes with the team before implementation.

---

**Remember:** Code quality and maintainability are everyone's responsibility.
