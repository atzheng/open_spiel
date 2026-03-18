# Copyright 2019 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GPU-friendly JAX implementation of Liar's Poker.

This module implements the same game logic as liars_poker.py but using
pure JAX operations so it can be JIT-compiled and vmapped over batches
of environments.

Design principles:
  - All state is stored in a `LiarsPokerState` chex dataclass (a JAX pytree).
  - All functions are pure: they take a state and return a new state.
  - No Python control flow (if/else) in hot paths — boolean masks are used.
  - Static game configuration lives in `LiarsPokerConfig` (a plain dataclass,
    treated as a compile-time constant by JAX).

Typical usage::

    config = LiarsPokerConfig(num_players=2, hand_length=5, num_digits=5)
    state = new_initial_state(config)

    # JIT-compile apply_action for speed:
    apply = jax.jit(lambda s, a: apply_action(s, config, a))

    # vmap over a batch of environments:
    batched_apply = jax.vmap(lambda s, a: apply_action(s, config, a))
"""

import dataclasses

import chex
import jax.numpy as jnp

CHALLENGE_ACTION = 0
BID_ACTION_OFFSET = 1

# Sentinel values for current_player_id(), matching pyspiel conventions.
CHANCE_PLAYER_ID = -1
TERMINAL_PLAYER_ID = -4


# ---------------------------------------------------------------------------
# Static configuration
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class LiarsPokerConfig:
  """Static game configuration (Python scalars, not traced by JAX).

  Because JAX traces through dynamic values, all game parameters that define
  array shapes must be plain Python ints here, not JAX arrays.
  """

  num_players: int = 2
  hand_length: int = 10
  num_digits: int = 10

  @property
  def total_cards(self) -> int:
    """Total number of cards dealt across all players."""
    return self.num_players * self.hand_length

  @property
  def max_bids(self) -> int:
    """Total number of distinct bid IDs (0-indexed bid action space)."""
    return self.hand_length * self.num_digits * self.num_players

  @property
  def num_actions(self) -> int:
    """Total size of the action space (0 = challenge, 1..max_bids = bids)."""
    return self.max_bids + 1


# ---------------------------------------------------------------------------
# Game state (JAX pytree via chex.dataclass)
# ---------------------------------------------------------------------------


@chex.dataclass(frozen=True)
class LiarsPokerState:
  """Full game state stored as JAX arrays.

  This is a `chex.dataclass` with `frozen=True`, which means:
    - All annotated fields are JAX array leaves in the pytree.
    - Instances are immutable; use `.replace(field=new_value)` to create
      updated copies.
    - `jax.vmap`, `jax.jit`, and `jax.lax.scan` all work out of the box.

  Fields:
    hands:              [num_players, hand_length] int32 – digit value at each
                        position. Undealt positions hold 0 (never counted).
    deal_step:          scalar int32 – number of cards dealt so far.
    bid_history:        [max_bids, num_players] int32 – 1 where player bid.
    challenge_history:  [max_bids, num_players] int32 – 1 where player
                        challenged.
    current_player:     scalar int32 in [0, num_players).
    bid_originator:     scalar int32; -1 if no bid has been made.
    current_bid_action: scalar int32; -1 if no bid has been made.
    num_challenges:     scalar int32 – challenges since last bid.
    is_rebid:           scalar bool – True when the most recent bid was a
                        rebid by the bid originator.
    winner:             scalar int32; -1 if game is not over.
    loser:              scalar int32; -1 if game is not over.
  """

  hands: chex.Array            # [num_players, hand_length], int32
  deal_step: chex.Array        # scalar int32

  bid_history: chex.Array       # [max_bids, num_players], int32
  challenge_history: chex.Array  # [max_bids, num_players], int32

  current_player: chex.Array    # scalar int32
  bid_originator: chex.Array    # scalar int32, -1 = no bid
  current_bid_action: chex.Array  # scalar int32, -1 = no bid
  num_challenges: chex.Array    # scalar int32
  is_rebid: chex.Array          # scalar bool

  winner: chex.Array  # scalar int32, -1 = not terminal
  loser: chex.Array   # scalar int32, -1 = not terminal


# ---------------------------------------------------------------------------
# State construction
# ---------------------------------------------------------------------------


def new_initial_state(config: LiarsPokerConfig) -> LiarsPokerState:
  """Returns the initial game state (before any cards are dealt)."""
  return LiarsPokerState(
      hands=jnp.zeros(
          (config.num_players, config.hand_length), dtype=jnp.int32
      ),
      deal_step=jnp.zeros((), dtype=jnp.int32),
      bid_history=jnp.zeros(
          (config.max_bids, config.num_players), dtype=jnp.int32
      ),
      challenge_history=jnp.zeros(
          (config.max_bids, config.num_players), dtype=jnp.int32
      ),
      current_player=jnp.zeros((), dtype=jnp.int32),
      bid_originator=jnp.full((), -1, dtype=jnp.int32),
      current_bid_action=jnp.full((), -1, dtype=jnp.int32),
      num_challenges=jnp.zeros((), dtype=jnp.int32),
      is_rebid=jnp.zeros((), dtype=jnp.bool_),
      winner=jnp.full((), -1, dtype=jnp.int32),
      loser=jnp.full((), -1, dtype=jnp.int32),
  )


# ---------------------------------------------------------------------------
# Query functions
# ---------------------------------------------------------------------------


def is_terminal(state: LiarsPokerState) -> chex.Array:
  """Returns True (scalar bool) if the game is over."""
  return (state.winner >= 0) | (state.loser >= 0)


def is_chance_node(
    state: LiarsPokerState, config: LiarsPokerConfig
) -> chex.Array:
  """Returns True (scalar bool) if we are still in the deal phase."""
  return state.deal_step < config.total_cards


def current_player_id(
    state: LiarsPokerState, config: LiarsPokerConfig
) -> chex.Array:
  """Returns the ID of the player to act.

  Returns:
    TERMINAL_PLAYER_ID (-4) if the game is over.
    CHANCE_PLAYER_ID (-1)   during the deal phase.
    0 .. num_players-1      otherwise.
  """
  return jnp.where(
      is_terminal(state),
      jnp.int32(TERMINAL_PLAYER_ID),
      jnp.where(
          is_chance_node(state, config),
          jnp.int32(CHANCE_PLAYER_ID),
          state.current_player,
      ),
  )


def chance_probabilities(config: LiarsPokerConfig) -> chex.Array:
  """Returns the uniform probability over the num_digits chance outcomes.

  The digit outcomes match the original deck order [1, 2, ..., num_digits-1, 0],
  where the action/outcome value equals the digit face value.
  """
  return jnp.ones(config.num_digits, dtype=jnp.float32) / config.num_digits


def legal_actions_mask(
    state: LiarsPokerState, config: LiarsPokerConfig
) -> chex.Array:
  """Returns a boolean mask of shape [num_actions] (True = legal action).

  Action 0 is the CHALLENGE action; actions 1..max_bids are bid actions.
  Masks out all actions when in the chance/terminal phases.
  """
  action_indices = jnp.arange(config.num_actions, dtype=jnp.int32)

  # Challenge is legal once at least one bid has been made.
  challenge_legal = state.current_bid_action >= 0

  # A rebid is possible when all non-originator players have challenged
  # (and we have not yet executed a rebid this round).
  is_rebid_possible = (~state.is_rebid) & (
      state.num_challenges == config.num_players - 1
  )

  # A player may bid if they are not the current bid originator
  # OR if a rebid is possible (the originator may rebid).
  can_bid = (state.current_player != state.bid_originator) | is_rebid_possible

  # Bids must be strictly higher than the current bid.
  min_bid_action = jnp.where(
      state.current_bid_action < 0,
      jnp.int32(BID_ACTION_OFFSET),
      state.current_bid_action + 1,
  )

  challenge_mask = (action_indices == 0) & challenge_legal
  bid_mask = (
      (action_indices >= min_bid_action)
      & (action_indices <= config.max_bids)
      & can_bid
  )

  return challenge_mask | bid_mask


# ---------------------------------------------------------------------------
# Bid encoding helpers (match the original _decode_bid / encode_bid exactly)
# ---------------------------------------------------------------------------


def decode_bid(
    bid_id: chex.Array, config: LiarsPokerConfig
) -> tuple[chex.Array, chex.Array]:
  """Decodes a 0-indexed bid_id into (count, number).

  Matches LiarsPokerState._decode_bid() exactly.
  """
  number = bid_id % config.num_digits + 1
  count = bid_id // config.num_digits + 1
  return count, number


def encode_bid(
    count: chex.Array, number: chex.Array, config: LiarsPokerConfig
) -> chex.Array:
  """Encodes (count, number) into a 0-indexed bid_id.

  The bid action value is encode_bid(...) + BID_ACTION_OFFSET.
  Matches LiarsPokerState.encode_bid() exactly.
  """
  return (count - 1) * config.num_digits + (number - 1)


# ---------------------------------------------------------------------------
# State transition
# ---------------------------------------------------------------------------


def apply_action(
    state: LiarsPokerState,
    config: LiarsPokerConfig,
    action: chex.Array,
) -> LiarsPokerState:
  """Applies an action and returns the resulting state.

  This function is pure (no side effects), uses only JAX operations, and is
  compatible with `jax.jit` and `jax.vmap`.

  Boolean masks select the correct update path for each of the three action
  types (chance deal, challenge, bid) without any Python branching.

  Args:
    state:   The current game state.
    config:  Static game configuration.
    action:  The action to apply as a scalar int32 JAX array.

  Returns:
    A new LiarsPokerState reflecting the action.
  """
  action = jnp.int32(action)

  # Determine which of the three action types applies.  All three flags are
  # mutually exclusive; at most one is True.
  terminal = is_terminal(state)
  chance = is_chance_node(state, config) & ~terminal
  not_chance = ~chance & ~terminal
  is_challenge = not_chance & (action == CHALLENGE_ACTION)
  is_bid = not_chance & (action != CHALLENGE_ACTION)

  # ------------------------------------------------------------------
  # CHANCE: deal a digit into the current player's hand.
  # ------------------------------------------------------------------
  # deal_step % num_players gives the receiving player; // gives the slot.
  deal_player = state.deal_step % config.num_players
  deal_slot = state.deal_step // config.num_players

  # Compute a candidate updated hands array (safe even when out of range,
  # because JAX clamps OOB scatter indices; jnp.where selects the original
  # when chance=False).
  # Store action + 1 so dealt digits are 1..num_digits, matching the 1-indexed
  # bid_number returned by decode_bid.  Undealt slots stay 0 (never counted).
  updated_hands = state.hands.at[deal_player, deal_slot].set(action + 1)
  new_hands = jnp.where(chance, updated_hands, state.hands)
  new_deal_step = state.deal_step + chance.astype(jnp.int32)

  # ------------------------------------------------------------------
  # CHALLENGE: record and check whether counting should occur.
  # ------------------------------------------------------------------
  # Use bid_id=0 as a safe fallback when no bid has been placed yet
  # (is_challenge will be False in that case, so the write is harmless).
  safe_chall_bid_idx = jnp.where(
      is_challenge,
      state.current_bid_action - BID_ACTION_OFFSET,
      jnp.int32(0),
  )
  new_challenge_history = state.challenge_history.at[
      safe_chall_bid_idx, state.current_player
  ].add(is_challenge.astype(jnp.int32))

  new_num_challenges = state.num_challenges + is_challenge.astype(jnp.int32)

  # Counting occurs when all required players have challenged:
  #   - Non-rebid: all num_players players must challenge.
  #   - Rebid:     all but the originator (num_players - 1) must challenge.
  should_count_non_rebid = (~state.is_rebid) & (
      new_num_challenges == config.num_players
  )
  should_count_rebid = state.is_rebid & (
      new_num_challenges == config.num_players - 1
  )
  should_count = is_challenge & (should_count_non_rebid | should_count_rebid)

  # Decode the current bid to check the count.
  bid_id = jnp.where(
      state.current_bid_action >= 0,
      state.current_bid_action - BID_ACTION_OFFSET,
      jnp.int32(0),
  )
  bid_count, bid_number = decode_bid(bid_id, config)

  # Count matching digits across all hands.  Undealt slots hold 0 and are
  # never counted since bid_number >= 1; dealt digits are stored as 1..num_digits.
  matches = jnp.sum(state.hands == bid_number)
  bidder_wins = matches >= bid_count

  new_winner = jnp.where(
      should_count & bidder_wins, state.bid_originator, state.winner
  )
  new_loser = jnp.where(
      should_count & ~bidder_wins, state.bid_originator, state.loser
  )

  # ------------------------------------------------------------------
  # BID: record the bid and update bid originator / rebid state.
  # ------------------------------------------------------------------
  # Use bid_id=0 as a safe fallback when action=0 (challenge); the write
  # value will be 0 (is_bid=False), making it a no-op.
  safe_bid_idx = jnp.where(is_bid, action - BID_ACTION_OFFSET, jnp.int32(0))
  new_bid_history = state.bid_history.at[
      safe_bid_idx, state.current_player
  ].add(is_bid.astype(jnp.int32))

  new_current_bid_action = jnp.where(
      is_bid, action, state.current_bid_action
  )
  new_bid_originator = jnp.where(
      is_bid, state.current_player, state.bid_originator
  )

  # is_rebid is True when the bid originator bids again (checked *before*
  # updating bid_originator so we compare against the previous originator).
  is_rebid_update = state.current_player == state.bid_originator
  new_is_rebid = jnp.where(is_bid, is_rebid_update, state.is_rebid)

  # Reset challenge counter whenever a new bid is placed.
  new_num_challenges_final = jnp.where(
      is_bid, jnp.int32(0), new_num_challenges
  )

  # ------------------------------------------------------------------
  # Advance current_player (always, for all action types).
  # ------------------------------------------------------------------
  new_current_player = (state.current_player + 1) % config.num_players

  return state.replace(
      hands=new_hands,
      deal_step=new_deal_step,
      bid_history=new_bid_history,
      challenge_history=new_challenge_history,
      current_player=new_current_player,
      bid_originator=new_bid_originator,
      current_bid_action=new_current_bid_action,
      num_challenges=new_num_challenges_final,
      is_rebid=new_is_rebid,
      winner=new_winner,
      loser=new_loser,
  )


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def observation_size(
    config: LiarsPokerConfig,
    include_private_hand: bool = True,
    include_public: bool = True,
    include_history: bool = True,
) -> int:
  """Returns the length of the flat observation tensor for the given flags.

  Mirrors the piece list in LiarsPokerObserver.__init__:
    - player one-hot:          num_players          (always)
    - private hand digits:     hand_length          (if include_private_hand)
    - rebid_state:             1                    (if include_public)
    - counts_state:            1                    (if include_public)
    - bid_history (flat):      max_bids*num_players (if include_public & history)
    - challenge_history (flat):max_bids*num_players (if include_public & history)
  """
  size = config.num_players
  if include_private_hand:
    size += config.hand_length
  if include_public:
    size += 2  # rebid_state + counts_state
    if include_history:
      size += 2 * config.max_bids * config.num_players
  return size


def observation_tensor(
    state: LiarsPokerState,
    config: LiarsPokerConfig,
    player: chex.Array,
    include_private_hand: bool = True,
    include_public: bool = True,
    include_history: bool = True,
) -> chex.Array:
  """Returns a flat float32 observation tensor from the PoV of `player`.

  Matches LiarsPokerObserver.set_from() exactly.  The flags select which
  pieces to include, mirroring the IIGObservationType options:

    - Default (public, no history):
        ``observation_tensor(state, config, player)``
        → player + private_hand + rebid_state + counts_state

    - Perfect-recall (public + history):
        ``observation_tensor(state, config, player, include_history=True)``
        → adds bid_history and challenge_history

  Args:
    state:               The game state.
    config:              Static game configuration.
    player:              Scalar int32 JAX array — the observing player.
    include_private_hand: Include the player's own hand digits.
    include_public:      Include rebid/counts flags (and optionally history).
    include_history:     Include bid/challenge histories (requires
                         include_public=True).

  Returns:
    float32 array of length ``observation_size(config, ...)``.
  """
  pieces = []

  # --- player one-hot ---
  player_onehot = (
      jnp.arange(config.num_players, dtype=jnp.int32) == player
  ).astype(jnp.float32)
  pieces.append(player_onehot)

  # --- private hand ---
  # Only populated once dealing is complete (matches original: hand included
  # only when len(state.hands[player]) == hand_length).
  if include_private_hand:
    dealing_done = state.deal_step >= config.total_cards
    hand = jnp.where(
        dealing_done,
        state.hands[player].astype(jnp.float32),
        jnp.zeros(config.hand_length, dtype=jnp.float32),
    )
    pieces.append(hand)

  # --- public pieces ---
  if include_public:
    pieces.append(
        jnp.array([state.is_rebid.astype(jnp.float32)], dtype=jnp.float32)
    )
    pieces.append(
        jnp.array(
            [is_terminal(state).astype(jnp.float32)], dtype=jnp.float32
        )
    )

    if include_history:
      pieces.append(state.bid_history.astype(jnp.float32).ravel())
      pieces.append(state.challenge_history.astype(jnp.float32).ravel())

  return jnp.concatenate(pieces)


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------


def returns(
    state: LiarsPokerState, config: LiarsPokerConfig
) -> chex.Array:
  """Returns the reward array of shape [num_players].

  Matches LiarsPokerState.returns() exactly:
    - If the bidder wins: bidder gets (num_players - 1), everyone else gets -1.
    - If the bidder loses: bidder gets -(num_players - 1), everyone else gets +1.
    - Otherwise: all zeros (game not yet over).
  """
  player_ids = jnp.arange(config.num_players, dtype=jnp.int32)
  is_originator = player_ids == state.bid_originator

  winner_rewards = jnp.where(
      is_originator,
      jnp.float32(config.num_players - 1),
      jnp.float32(-1.0),
  )
  loser_rewards = jnp.where(
      is_originator,
      jnp.float32(-(config.num_players - 1)),
      jnp.float32(1.0),
  )
  zero_rewards = jnp.zeros(config.num_players, dtype=jnp.float32)

  return jnp.where(
      state.winner >= 0,
      winner_rewards,
      jnp.where(state.loser >= 0, loser_rewards, zero_rewards),
  )
