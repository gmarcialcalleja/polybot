CREATE TABLE games (
    season INTEGER NOT NULL, game_id VARCHAR PRIMARY KEY, game_date DATE NOT NULL,
    tipoff_utc TIMESTAMPTZ NOT NULL, completed_at TIMESTAMPTZ, season_type VARCHAR NOT NULL,
    home_id VARCHAR NOT NULL, away_id VARCHAR NOT NULL, home VARCHAR NOT NULL, away VARCHAR NOT NULL,
    home_pts INTEGER NOT NULL, away_pts INTEGER NOT NULL, venue VARCHAR, playoff_round VARCHAR,
    series_game INTEGER, espn_game_id VARCHAR, score_reconciled BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE TABLE player_games (
    season INTEGER NOT NULL, game_id VARCHAR NOT NULL, player_id VARCHAR NOT NULL,
    player VARCHAR NOT NULL, team_id VARCHAR NOT NULL, team VARCHAR NOT NULL, opponent VARCHAR NOT NULL,
    home BOOLEAN NOT NULL, played BOOLEAN, minutes DOUBLE, pts INTEGER, fga INTEGER, three_pa INTEGER,
    fta INTEGER, turnovers INTEGER, reb INTEGER, ast INTEGER, stl INTEGER, blk INTEGER, pf INTEGER,
    espn_player_id VARCHAR, PRIMARY KEY (game_id, player_id)
);
CREATE TABLE availability (
    season INTEGER NOT NULL, game_id VARCHAR NOT NULL, player_id VARCHAR NOT NULL, team VARCHAR,
    status VARCHAR, reason VARCHAR, source VARCHAR NOT NULL, source_at TIMESTAMPTZ,
    observed_at TIMESTAMPTZ, postgame BOOLEAN NOT NULL
);
CREATE TABLE game_lines (
    season INTEGER NOT NULL, game_id VARCHAR NOT NULL, source VARCHAR NOT NULL, provider VARCHAR,
    stage VARCHAR, home_spread DOUBLE, total DOUBLE, home_implied DOUBLE, away_implied DOUBLE,
    observed_at TIMESTAMPTZ
);
CREATE TABLE exchange_markets (
    season INTEGER NOT NULL, game_id VARCHAR NOT NULL, player_id VARCHAR, player VARCHAR NOT NULL,
    venue VARCHAR NOT NULL, market_id VARCHAR NOT NULL, over_token VARCHAR, under_token VARCHAR,
    threshold INTEGER NOT NULL, opened_at TIMESTAMPTZ, settled_at TIMESTAMPTZ,
    result VARCHAR, yes_payout DOUBLE, rules VARCHAR, PRIMARY KEY (venue, market_id)
);
CREATE TABLE exchange_prices (
    season INTEGER NOT NULL, venue VARCHAR NOT NULL, market_id VARCHAR NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL, interval_seconds INTEGER, side VARCHAR NOT NULL,
    bid DOUBLE, ask DOUBLE, price DOUBLE, depth_usd DOUBLE, source VARCHAR NOT NULL,
    PRIMARY KEY (venue, market_id, observed_at, side, source)
);
