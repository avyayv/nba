"""Data collection: everything between the NBA's CDN and a clean table of possessions.

client.py   fetch schedule, box scores and play-by-play from cdn.nba.com (cached, rate-limited)
games.py    turn one game's raw feed into lineups, possessions and per-player box rows
seasons.py  load, validate and cache whole seasons of parsed games
"""
