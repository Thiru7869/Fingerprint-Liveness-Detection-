"""MongoDB Atlas persistence layer.

Import `database` for connectivity state, or the repository singletons in
`repositories` for data access. Everything degrades gracefully when no
MONGODB_URI is configured - see client.py's module docstring.
"""
