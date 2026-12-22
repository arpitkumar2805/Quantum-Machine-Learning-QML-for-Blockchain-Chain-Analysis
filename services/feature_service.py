"""Canonical feature schema shared by preprocessing, classical, quantum, and
prediction code paths.

FEATURE_CATALOG is the single source of truth for every engineered feature:
what it means, which raw historical CSV column it comes from (if any),
what type it is, and whether it can actually be populated offline (from the
static historical dataset) and/or live (from real Ethereum chain data).

FEATURE_NAMES is derived from the catalog and only includes features that
are offline-available — i.e. features we can honestly compute from the
historical dataset today. A feature that cannot be honestly sourced is
listed in the catalog (so its live/offline status is documented) but is
NOT included in FEATURE_NAMES, and is never faked via a substitute column.
"""

FLAG_COLUMN_CANDIDATES = ('FLAG', 'flag')

# Bump whenever FEATURE_CATALOG's set of offline-available features or their
# meaning changes, so persisted model runs can record which schema they were
# trained against.
FEATURE_SCHEMA_VERSION = '1.0.0'

FEATURE_CATALOG = [
    {
        'name': 'val_in',
        'description': 'Total Ether value received by the address across all historical transactions.',
        'source_historical_column': 'total ether received',
        'source_live': 'Sum of tx.value for confirmed incoming transactions to the address.',
        'dtype': 'float',
        'offline_available': True,
        'live_available': True,
    },
    {
        'name': 'val_out',
        'description': 'Total Ether value sent by the address across all historical transactions.',
        'source_historical_column': 'total Ether sent',
        'source_live': 'Sum of tx.value for confirmed outgoing transactions from the address.',
        'dtype': 'float',
        'offline_available': True,
        'live_available': True,
    },
    {
        'name': 'sent_tnx',
        'description': 'Count of transactions sent by the address.',
        'source_historical_column': 'Sent tnx',
        'source_live': 'Count of confirmed outgoing transactions for the address.',
        'dtype': 'int',
        'offline_available': True,
        'live_available': True,
    },
    {
        'name': 'received_tnx',
        'description': 'Count of transactions received by the address.',
        'source_historical_column': 'Received Tnx',
        'source_live': 'Count of confirmed incoming transactions for the address.',
        'dtype': 'int',
        'offline_available': True,
        'live_available': True,
    },
    {
        'name': 'avg val sent',
        'description': 'Average Ether value per outgoing transaction.',
        'source_historical_column': 'avg val sent',
        'source_live': 'val_out / sent_tnx over the observed window.',
        'dtype': 'float',
        'offline_available': True,
        'live_available': True,
    },
    {
        'name': 'avg val received',
        'description': 'Average Ether value per incoming transaction.',
        'source_historical_column': 'avg val received',
        'source_live': 'val_in / received_tnx over the observed window.',
        'dtype': 'float',
        'offline_available': True,
        'live_available': True,
    },
    {
        'name': 'avg gas received',
        'description': (
            'Average gas fee paid on transactions received by the address. '
            'NOT present in the historical dataset — ethereum_fraud.csv carries '
            'no gas price/gas used columns at all. Previously this was '
            "incorrectly populated from the unrelated 'min value received' "
            'column; that mapping has been removed. This feature is only '
            'available once live transaction receipts (gasUsed, effectiveGasPrice) '
            'are ingested (Phase 7) and is never substituted with a proxy column '
            'or a zero fallback in the meantime.'
        ),
        'source_historical_column': None,
        'source_live': 'avg(receipt.gasUsed * receipt.effectiveGasPrice) for incoming transactions.',
        'dtype': 'float',
        'offline_available': False,
        'live_available': True,
    },
]

# Only features we can honestly populate from the historical dataset today.
FEATURE_NAMES = [f['name'] for f in FEATURE_CATALOG if f['offline_available']]

# Exact 1:1 renames from raw historical column -> engineered feature name.
# Only includes mappings where the source column genuinely represents the
# target feature (no proxy/surrogate substitutions).
COLUMN_MAPPING = {
    f['source_historical_column']: f['name']
    for f in FEATURE_CATALOG
    if f['offline_available'] and f['source_historical_column'] != f['name']
}


def get_feature_catalog():
    return FEATURE_CATALOG


def resolve_flag_column(df):
    """Return the name of the fraud-label column present in df, or None if
    the dataset carries no label at all (caller must decide how to handle
    an unlabeled dataset — this function does not invent one)."""
    for candidate in FLAG_COLUMN_CANDIDATES:
        if candidate in df.columns:
            return candidate
    return None


def apply_column_mapping(df):
    """Return a copy of df with engineered feature columns added wherever
    a source column from COLUMN_MAPPING is present and the target isn't
    already defined. Never fabricates a column that isn't genuinely present."""
    df = df.copy()
    for source_col, target_col in COLUMN_MAPPING.items():
        if source_col in df.columns and target_col not in df.columns:
            df[target_col] = df[source_col]
    return df
