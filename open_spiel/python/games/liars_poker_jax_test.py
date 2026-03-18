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

"""Tests for the JAX Liar's Poker implementation.

Each test verifies that `liars_poker_jax` produces identical results to the
reference `liars_poker` (pyspiel) implementation for the same sequence of
actions.
"""

import numpy as np
from absl.testing import absltest

import jax
import jax.numpy as jnp

from open_spiel.python.games import liars_poker
from open_spiel.python.games import liars_poker_jax
import pyspiel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _apply_jax(config, actions):
  """Applies a list of actions to a fresh JAX state."""
  state = liars_poker_jax.new_initial_state(config)
  for action in actions:
    state = liars_poker_jax.apply_action(state, config, jnp.int32(action))
  return state


def _apply_orig(game, actions):
  """Applies a list of actions to a fresh original state."""
  state = game.new_initial_state()
  for action in actions:
    state.apply_action(action)
  return state


def _jax_deal(orig_deal_actions):
  """Convert original-Python chance actions (face values) to JAX action indices.

  Original Python's chance_outcomes() returns face values (e.g. [1,2,3] for a
  3-digit deck). JAX uses 0-indexed actions; after the fix, JAX stores action+1,
  so action k stores face value k+1. To get the same stored face value as
  original Python, pass face_value - 1 as the JAX action.
  """
  return [a - 1 for a in orig_deal_actions]


def _make_pair(num_players=2, hand_length=3, num_digits=3):
  config = liars_poker_jax.LiarsPokerConfig(
      num_players=num_players,
      hand_length=hand_length,
      num_digits=num_digits,
  )
  game = liars_poker.LiarsPoker(
      {"players": num_players, "hand_length": hand_length, "num_digits": num_digits}
  )
  return config, game


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class LiarsPokerJaxTest(absltest.TestCase):

  # --- Initial state --------------------------------------------------------

  def test_initial_state_fields(self):
    config, _ = _make_pair()
    state = liars_poker_jax.new_initial_state(config)

    np.testing.assert_array_equal(
        state.hands, np.zeros((2, 3), dtype=np.int32)
    )
    self.assertEqual(int(state.deal_step), 0)
    self.assertEqual(int(state.bid_originator), -1)
    self.assertEqual(int(state.current_bid_action), -1)
    self.assertEqual(int(state.num_challenges), 0)
    self.assertFalse(bool(state.is_rebid))
    self.assertEqual(int(state.winner), -1)
    self.assertEqual(int(state.loser), -1)

  def test_initial_state_is_chance(self):
    config, _ = _make_pair()
    state = liars_poker_jax.new_initial_state(config)
    self.assertTrue(bool(liars_poker_jax.is_chance_node(state, config)))
    self.assertFalse(bool(liars_poker_jax.is_terminal(state)))
    self.assertEqual(
        int(liars_poker_jax.current_player_id(state, config)),
        liars_poker_jax.CHANCE_PLAYER_ID,
    )

  # --- Deal phase -----------------------------------------------------------

  def test_deal_phase_populates_hands_correctly(self):
    """Cards are distributed to players in round-robin order."""
    config, _ = _make_pair(num_players=2, hand_length=3)
    # JAX action k stores face value k+1; use action 0→face 1, action 1→face 2.
    deal_actions = _jax_deal([1, 2, 1, 2, 1, 2])  # [0, 1, 0, 1, 0, 1]
    state = _apply_jax(config, deal_actions)

    expected = np.array([[1, 1, 1], [2, 2, 2]], dtype=np.int32)
    np.testing.assert_array_equal(state.hands, expected)
    self.assertFalse(bool(liars_poker_jax.is_chance_node(state, config)))
    self.assertEqual(int(state.deal_step), 6)
    self.assertEqual(int(state.current_player), 0)

  def test_deal_phase_chance_not_over_until_last_card(self):
    config, _ = _make_pair(num_players=2, hand_length=3)
    state = liars_poker_jax.new_initial_state(config)
    for i, digit in enumerate([1, 2, 1, 2, 1, 2]):
      self.assertTrue(bool(liars_poker_jax.is_chance_node(state, config)))
      state = liars_poker_jax.apply_action(state, config, jnp.int32(digit))
    self.assertFalse(bool(liars_poker_jax.is_chance_node(state, config)))

  # --- Bid history matching -------------------------------------------------

  def test_bid_history_matches_original(self):
    """bid_history must be identical to the original after two bids."""
    config, game = _make_pair()
    deal_actions = [1, 2, 1, 2, 1, 2]
    # Player 0 bids action 2, player 1 bids action 4.
    actions = deal_actions + [2, 4]

    orig = _apply_orig(game, actions)
    jax_state = _apply_jax(config, actions)

    np.testing.assert_array_equal(
        np.array(jax_state.bid_history), orig.bid_history
    )

  # --- Challenge history matching -------------------------------------------

  def test_challenge_history_matches_original(self):
    """challenge_history must be identical to the original."""
    config, game = _make_pair()
    deal_actions = [1, 2, 1, 2, 1, 2]
    challenge = liars_poker.CHALLENGE_ACTION
    # Player 0 bids 2, player 1 challenges, player 0 challenges (game ends).
    actions = deal_actions + [2, challenge, challenge]

    orig = _apply_orig(game, actions)
    jax_state = _apply_jax(config, actions)

    np.testing.assert_array_equal(
        np.array(jax_state.challenge_history), orig.challenge_history
    )

  # --- Terminal outcomes matching -------------------------------------------

  def test_deterministic_loser_matches_original(self):
    """Bidding too high: bidder should lose (matches original)."""
    config, game = _make_pair()
    # Player 0 gets three 1s; player 1 gets three 2s.
    deal_actions = [1, 2, 1, 2, 1, 2]
    # Bid "4 of 1" — only 3 ones exist, so bidder loses.
    tmp = game.new_initial_state()
    bid_4_ones = tmp.encode_bid(4, 1) + liars_poker.BID_ACTION_OFFSET
    challenge = liars_poker.CHALLENGE_ACTION
    actions = deal_actions + [bid_4_ones, challenge, challenge]

    orig = _apply_orig(game, actions)
    jax_state = _apply_jax(config, actions)

    self.assertTrue(orig.is_terminal())
    self.assertTrue(bool(liars_poker_jax.is_terminal(jax_state)))
    self.assertEqual(orig.loser(), 0)
    self.assertEqual(int(jax_state.loser), 0)
    self.assertEqual(int(jax_state.winner), -1)
    np.testing.assert_allclose(
        np.array(liars_poker_jax.returns(jax_state, config)),
        orig.returns(),
    )

  def test_deterministic_winner_matches_original(self):
    """Bidding exactly right: bidder wins (matches original)."""
    config, game = _make_pair()
    deal_actions = [1, 2, 1, 2, 1, 2]
    tmp = game.new_initial_state()
    # Bid "3 of 1" — exactly 3 ones exist, so bidder wins.
    bid_3_ones = tmp.encode_bid(3, 1) + liars_poker.BID_ACTION_OFFSET
    challenge = liars_poker.CHALLENGE_ACTION
    orig_actions = deal_actions + [bid_3_ones, challenge, challenge]
    jax_actions = _jax_deal(deal_actions) + [bid_3_ones, challenge, challenge]

    orig = _apply_orig(game, orig_actions)
    jax_state = _apply_jax(config, jax_actions)

    self.assertTrue(bool(liars_poker_jax.is_terminal(jax_state)))
    self.assertEqual(orig.winner(), 0)
    self.assertEqual(int(jax_state.winner), 0)
    self.assertEqual(int(jax_state.loser), -1)
    np.testing.assert_allclose(
        np.array(liars_poker_jax.returns(jax_state, config)),
        orig.returns(),
    )

  def test_bid_on_displayed_digit_matches_hand(self):
    """Bidding on digit k should win when digit k exists in a hand.

    Regression for the bug where stored hand digits (0..num_digits-1) were
    compared against bid_numbers (1..num_digits), making every bid resolve
    against the wrong digit.

    Fix: chance dealing stores action + 1, so stored digits are 1..num_digits
    and match bid_number directly.

    Scenario: P0 receives digit 2 (chance action 1 → stored 1+1=2).
    P1 bids "1×2" (action 2, bid_id=1, number=2). After both challenge,
    resolution checks stored == 2; P0 has it → P1 wins.
    """
    config = liars_poker_jax.LiarsPokerConfig(
        num_players=2, hand_length=1, num_digits=10
    )
    challenge = liars_poker_jax.CHALLENGE_ACTION
    state = _apply_jax(config, [
        1, 0,         # deal: P0=stored 2 (action 1+1), P1=stored 1 (action 0+1)
        1,            # P0 bids action 1  ("1×1", number=1)
        2,            # P1 bids action 2  ("1×2", number=2) — P0 holds digit 2
        challenge,    # P0 challenges
        challenge,    # P1 challenges -> resolve on P1's bid
    ])
    # stored==2: P0 has it (1 match >= count 1) -> P1 (bidder) wins.
    self.assertEqual(int(state.winner), 1)
    self.assertEqual(int(state.loser), -1)

  # --- Rebid ----------------------------------------------------------------

  def test_rebid_matches_original(self):
    """Rebid scenario: originator rebids after all others challenge."""
    config, game = _make_pair()
    deal_actions = [1, 2, 1, 2, 1, 2]
    challenge = liars_poker.CHALLENGE_ACTION
    # Player 0 bids 2, player 1 challenges, player 0 rebids 3,
    # player 1 challenges again → game ends.
    bid_actions = [2, challenge, 3, challenge]
    orig = _apply_orig(game, deal_actions + bid_actions)
    jax_state = _apply_jax(config, _jax_deal(deal_actions) + bid_actions)

    self.assertTrue(orig.is_terminal())
    self.assertTrue(bool(liars_poker_jax.is_terminal(jax_state)))
    np.testing.assert_allclose(
        np.array(liars_poker_jax.returns(jax_state, config)),
        orig.returns(),
    )

  def test_rebid_then_new_bid_matches_original(self):
    """After a rebid, another player can make a new bid."""
    config, game = _make_pair()
    deal_actions = [1, 2, 1, 2, 1, 2]
    challenge = liars_poker.CHALLENGE_ACTION
    # Player 0 bids 2, player 1 challenges, player 0 rebids 3,
    # player 1 bids 4 (new bid), player 0 challenges, player 1 challenges.
    bid_actions = [2, challenge, 3, 4, challenge, challenge]
    orig = _apply_orig(game, deal_actions + bid_actions)
    jax_state = _apply_jax(config, _jax_deal(deal_actions) + bid_actions)

    self.assertTrue(orig.is_terminal())
    self.assertTrue(bool(liars_poker_jax.is_terminal(jax_state)))
    np.testing.assert_allclose(
        np.array(liars_poker_jax.returns(jax_state, config)),
        orig.returns(),
    )

  # --- Legal action masks ---------------------------------------------------

  def test_legal_mask_after_deal_matches_original(self):
    """Legal actions just after dealing match the original."""
    config, game = _make_pair()
    deal_actions = [1, 2, 1, 2, 1, 2]

    orig = _apply_orig(game, deal_actions)
    jax_state = _apply_jax(config, deal_actions)

    orig_legal = set(orig.legal_actions())
    mask = liars_poker_jax.legal_actions_mask(jax_state, config)
    jax_legal = set(int(i) for i in np.where(np.array(mask))[0])
    self.assertEqual(jax_legal, orig_legal)

  def test_legal_mask_after_bid_matches_original(self):
    """Legal actions after the first bid match the original."""
    config, game = _make_pair()
    deal_actions = [1, 2, 1, 2, 1, 2]
    actions = deal_actions + [2]  # player 0 bids action 2

    orig = _apply_orig(game, actions)
    jax_state = _apply_jax(config, actions)

    orig_legal = set(orig.legal_actions())
    mask = liars_poker_jax.legal_actions_mask(jax_state, config)
    jax_legal = set(int(i) for i in np.where(np.array(mask))[0])
    self.assertEqual(jax_legal, orig_legal)

  def test_legal_mask_when_rebid_possible(self):
    """Originator can rebid when all others have challenged."""
    config, game = _make_pair()
    deal_actions = [1, 2, 1, 2, 1, 2]
    challenge = liars_poker.CHALLENGE_ACTION
    # After player 1 challenges, player 0 (originator) should be able to rebid.
    actions = deal_actions + [2, challenge]

    orig = _apply_orig(game, actions)
    jax_state = _apply_jax(config, actions)

    orig_legal = set(orig.legal_actions())
    mask = liars_poker_jax.legal_actions_mask(jax_state, config)
    jax_legal = set(int(i) for i in np.where(np.array(mask))[0])
    self.assertEqual(jax_legal, orig_legal)

  # --- Random game (full comparison) ----------------------------------------

  def _run_random_game(self, config, game, rng):
    """Runs a single random game comparing JAX vs original at every step."""
    orig = game.new_initial_state()
    jax_state = liars_poker_jax.new_initial_state(config)

    for _ in range(300):  # well above max_game_length
      if orig.is_terminal():
        break
      is_chance = orig.current_player() == pyspiel.PlayerId.CHANCE
      if is_chance:
        outcomes, probs = zip(*orig.chance_outcomes())
        action = int(rng.choice(outcomes, p=probs))
      else:
        action = int(rng.choice(orig.legal_actions()))

      orig.apply_action(action)
      # Original Python's chance actions are face values (1-indexed for this
      # deck); JAX actions are 0-indexed (stores action+1 = face value).
      jax_action = action - 1 if is_chance else action
      jax_state = liars_poker_jax.apply_action(
          jax_state, config, jnp.int32(jax_action)
      )

      # Compare histories and terminal flags after every step.
      np.testing.assert_array_equal(
          np.array(jax_state.bid_history),
          orig.bid_history,
          err_msg=f"bid_history mismatch after action {action}",
      )
      np.testing.assert_array_equal(
          np.array(jax_state.challenge_history),
          orig.challenge_history,
          err_msg=f"challenge_history mismatch after action {action}",
      )
      self.assertEqual(int(jax_state.winner), orig.winner())
      self.assertEqual(int(jax_state.loser), orig.loser())

    self.assertTrue(orig.is_terminal())
    self.assertTrue(bool(liars_poker_jax.is_terminal(jax_state)))
    np.testing.assert_allclose(
        np.array(liars_poker_jax.returns(jax_state, config)), orig.returns()
    )

  def test_random_game_2p_3h_3d(self):
    config, game = _make_pair(num_players=2, hand_length=3, num_digits=3)
    rng = np.random.default_rng(0)
    for _ in range(20):
      self._run_random_game(config, game, rng)

  def test_random_game_3p_2h_3d(self):
    """3-player game self-consistency: terminal state and returns are valid.

    The reference implementation hardcodes num_players=2 in its GameInfo, so we
    cannot compare against it for 3-player games.  Instead we verify that:
      - the game eventually terminates,
      - exactly one of winner/loser is set,
      - returns sum to zero.
    """
    config = liars_poker_jax.LiarsPokerConfig(
        num_players=3, hand_length=2, num_digits=3
    )
    rng = np.random.default_rng(1)

    for _ in range(10):
      state = liars_poker_jax.new_initial_state(config)
      for _ in range(300):
        if bool(liars_poker_jax.is_terminal(state)):
          break
        if bool(liars_poker_jax.is_chance_node(state, config)):
          # Pick a random digit (0-indexed into num_digits deck)
          digit = int(rng.integers(1, config.num_digits + 1))
          # Map last digit (num_digits) to 0 to match original deck ordering
          if digit == config.num_digits:
            digit = 0
          action = digit
        else:
          mask = np.array(liars_poker_jax.legal_actions_mask(state, config))
          legal = np.where(mask)[0]
          action = int(rng.choice(legal))
        state = liars_poker_jax.apply_action(state, config, jnp.int32(action))

      self.assertTrue(bool(liars_poker_jax.is_terminal(state)))
      # Exactly one of winner/loser is set.
      has_winner = int(state.winner) >= 0
      has_loser = int(state.loser) >= 0
      self.assertTrue(has_winner ^ has_loser)
      # Returns sum to zero (zero-sum game).
      r = np.array(liars_poker_jax.returns(state, config))
      self.assertAlmostEqual(float(np.sum(r)), 0.0, places=5)

  # --- JAX-specific capabilities --------------------------------------------

  def test_jit_apply_action(self):
    """`apply_action` can be JIT-compiled."""
    config, _ = _make_pair()
    jit_apply = jax.jit(
        lambda s, a: liars_poker_jax.apply_action(s, config, a)
    )
    state = liars_poker_jax.new_initial_state(config)
    # Deal two cards.
    state = jit_apply(state, jnp.int32(1))
    state = jit_apply(state, jnp.int32(2))
    self.assertEqual(int(state.deal_step), 2)

  def test_vmap_over_batch(self):
    """`apply_action` can be vmapped over a batch of states."""
    config, _ = _make_pair()
    batch_size = 8

    # Build a batch of identical initial states by stacking scalar arrays.
    single = liars_poker_jax.new_initial_state(config)
    # Stack along a new leading axis using tree_map.
    import jax
    batch = jax.tree_util.tree_map(
        lambda x: jnp.stack([x] * batch_size), single
    )

    batched_apply = jax.vmap(
        lambda s, a: liars_poker_jax.apply_action(s, config, a)
    )
    actions = jnp.array([1, 2, 1, 2, 3, 1, 2, 3], dtype=jnp.int32)
    new_batch = batched_apply(batch, actions)

    self.assertEqual(
        new_batch.hands.shape,
        (batch_size, config.num_players, config.hand_length),
    )
    self.assertEqual(new_batch.deal_step.shape, (batch_size,))
    # Each state advanced exactly one deal step.
    np.testing.assert_array_equal(new_batch.deal_step, np.ones(batch_size))

  def test_jit_vmap_full_game(self):
    """JIT + vmap can run an entire deal phase in one call."""
    config, _ = _make_pair(num_players=2, hand_length=3)
    batch_size = 4

    single = liars_poker_jax.new_initial_state(config)
    batch = jax.tree_util.tree_map(
        lambda x: jnp.stack([x] * batch_size), single
    )

    batched_apply = jax.jit(
        jax.vmap(lambda s, a: liars_poker_jax.apply_action(s, config, a))
    )

    # Deal the same sequence to all environments.
    deal_actions = [1, 2, 1, 2, 1, 2]
    for digit in deal_actions:
      batch = batched_apply(batch, jnp.full(batch_size, digit, dtype=jnp.int32))

    # All environments should now be past the deal phase.
    self.assertTrue(
        bool(jnp.all(~jax.vmap(lambda s: liars_poker_jax.is_chance_node(s, config))(batch)))
    )

  def test_pytree_structure(self):
    """LiarsPokerState is a valid JAX pytree (leaves + treedef round-trip)."""
    config, _ = _make_pair()
    state = liars_poker_jax.new_initial_state(config)
    leaves, treedef = jax.tree_util.tree_flatten(state)
    reconstructed = jax.tree_util.tree_unflatten(treedef, leaves)
    # All arrays should be identical.
    for orig_leaf, new_leaf in zip(leaves, jax.tree_util.tree_leaves(reconstructed)):
      np.testing.assert_array_equal(np.array(orig_leaf), np.array(new_leaf))

  def test_encode_decode_bid_roundtrip(self):
    """encode_bid and decode_bid are inverse operations."""
    config = liars_poker_jax.LiarsPokerConfig(
        num_players=2, hand_length=3, num_digits=3
    )
    for count in range(1, 7):
      for number in range(1, 4):
        bid_id = liars_poker_jax.encode_bid(
            jnp.int32(count), jnp.int32(number), config
        )
        got_count, got_number = liars_poker_jax.decode_bid(bid_id, config)
        self.assertEqual(int(got_count), count)
        self.assertEqual(int(got_number), number)

  def test_encode_bid_matches_original(self):
    """encode_bid matches LiarsPokerState.encode_bid."""
    config, game = _make_pair(hand_length=3, num_digits=3)
    orig_state = game.new_initial_state()
    for count in range(1, 7):
      for number in range(1, 4):
        orig_id = orig_state.encode_bid(count, number)
        jax_id = int(
            liars_poker_jax.encode_bid(
                jnp.int32(count), jnp.int32(number), config
            )
        )
        self.assertEqual(jax_id, orig_id)

  def test_chance_probabilities(self):
    """chance_probabilities returns uniform probs summing to 1."""
    config, _ = _make_pair(num_digits=5)
    probs = liars_poker_jax.chance_probabilities(config)
    self.assertEqual(probs.shape, (5,))
    np.testing.assert_allclose(np.sum(probs), 1.0, atol=1e-6)
    np.testing.assert_allclose(probs, np.full(5, 0.2), atol=1e-6)


  # --- Observation tensors --------------------------------------------------

  def _expected_obs_tensor(self, orig_state, player, config,
                           perfect_recall=False):
    """Builds the correct expected observation tensor directly from state fields.

    The original LiarsPokerObserver.set_from has a bug: it replaces dict
    views via plain assignment (e.g. self.dict["private_hand"] = ...) instead
    of writing in-place, so those pieces never reach observer.tensor.  We
    bypass the observer and construct the expected tensor ourselves.
    """
    num_players = config.num_players
    hand_length = config.hand_length
    pieces = []

    # player one-hot
    onehot = np.zeros(num_players, dtype=np.float32)
    onehot[player] = 1.0
    pieces.append(onehot)

    # private hand digits — zeros until dealing is complete
    if len(orig_state.hands[player]) == hand_length:
      pieces.append(np.asarray(orig_state.hands[player], dtype=np.float32))
    else:
      pieces.append(np.zeros(hand_length, dtype=np.float32))

    # public pieces
    pieces.append(np.array([float(orig_state.is_rebid)], dtype=np.float32))
    pieces.append(np.array([float(orig_state.is_terminal())], dtype=np.float32))

    if perfect_recall:
      pieces.append(orig_state.bid_history.astype(np.float32).ravel())
      pieces.append(orig_state.challenge_history.astype(np.float32).ravel())

    return np.concatenate(pieces)

  def test_observation_size(self):
    """observation_size returns the correct flat tensor length."""
    config, game = _make_pair(hand_length=3, num_digits=3)

    # Match default observer (public=True, no history):
    # player(2) + hand(3) + rebid(1) + counts(1) = 7
    self.assertEqual(
        liars_poker_jax.observation_size(
            config, include_private_hand=True, include_public=True,
            include_history=False
        ),
        7,
    )
    # Match perfect-recall observer:
    # 7 + bid_hist(18*2) + chall_hist(18*2) = 7 + 72 = 79
    self.assertEqual(
        liars_poker_jax.observation_size(
            config, include_private_hand=True, include_public=True,
            include_history=True
        ),
        7 + 2 * config.max_bids * config.num_players,
    )

  def test_observation_matches_original_after_deal(self):
    """Default observation (no history) matches original after dealing."""
    config, game = _make_pair()
    deal_actions = [1, 2, 1, 2, 1, 2]
    orig = _apply_orig(game, deal_actions)
    jax_state = _apply_jax(config, _jax_deal(deal_actions))

    for player in range(config.num_players):
      expected = self._expected_obs_tensor(orig, player, config,
                                           perfect_recall=False)
      got = np.array(
          liars_poker_jax.observation_tensor(
              jax_state, config, jnp.int32(player), include_history=False,
          )
      )
      np.testing.assert_allclose(got, expected, atol=1e-6,
                                 err_msg=f"player {player} mismatch")

  def test_observation_perfect_recall_matches_original(self):
    """Perfect-recall observation matches original after bids and challenges."""
    config, game = _make_pair()
    challenge = liars_poker.CHALLENGE_ACTION
    deal_actions = [1, 2, 1, 2, 1, 2]
    bid_actions = [2, challenge]
    orig = _apply_orig(game, deal_actions + bid_actions)
    jax_state = _apply_jax(config, _jax_deal(deal_actions) + bid_actions)

    for player in range(config.num_players):
      expected = self._expected_obs_tensor(orig, player, config,
                                           perfect_recall=True)
      got = np.array(
          liars_poker_jax.observation_tensor(
              jax_state, config, jnp.int32(player), include_history=True,
          )
      )
      np.testing.assert_allclose(got, expected, atol=1e-6,
                                 err_msg=f"player {player} mismatch")

  def test_observation_during_deal_phase(self):
    """Private hand is zeros during deal phase (matches original)."""
    config, game = _make_pair()
    # Only deal 1 card — both hands still incomplete.
    orig = _apply_orig(game, [1])
    jax_state = _apply_jax(config, [1])

    for player in range(config.num_players):
      expected = self._expected_obs_tensor(orig, player, config,
                                           perfect_recall=False)
      got = np.array(
          liars_poker_jax.observation_tensor(
              jax_state, config, jnp.int32(player), include_history=False,
          )
      )
      np.testing.assert_allclose(got, expected, atol=1e-6,
                                 err_msg=f"player {player}")

  def test_observation_terminal_counts_state(self):
    """counts_state bit is 1 after game ends."""
    config, game = _make_pair()
    tmp = game.new_initial_state()
    bid = tmp.encode_bid(4, 1) + liars_poker.BID_ACTION_OFFSET
    challenge = liars_poker.CHALLENGE_ACTION
    deal_actions = [1, 2, 1, 2, 1, 2]
    bid_actions = [bid, challenge, challenge]
    orig = _apply_orig(game, deal_actions + bid_actions)
    jax_state = _apply_jax(config, _jax_deal(deal_actions) + bid_actions)

    for player in range(config.num_players):
      expected = self._expected_obs_tensor(orig, player, config,
                                           perfect_recall=False)
      got = np.array(
          liars_poker_jax.observation_tensor(
              jax_state, config, jnp.int32(player), include_history=False,
          )
      )
      np.testing.assert_allclose(got, expected, atol=1e-6,
                                 err_msg=f"player {player}")

  def test_observation_tensor_jit_and_vmap(self):
    """observation_tensor can be JIT-compiled and vmapped over players."""
    config, _ = _make_pair()
    state = _apply_jax(config, [1, 2, 1, 2, 1, 2])  # fully dealt

    # JIT
    jit_obs = jax.jit(
        lambda s, p: liars_poker_jax.observation_tensor(
            s, config, p, include_history=False
        )
    )
    obs0 = jit_obs(state, jnp.int32(0))
    obs1 = jit_obs(state, jnp.int32(1))
    expected_size = liars_poker_jax.observation_size(
        config, include_history=False
    )
    self.assertEqual(obs0.shape, (expected_size,))
    # Player one-hot bits differ between player 0 and player 1.
    self.assertFalse(bool(jnp.array_equal(obs0, obs1)))

    # vmap over all players at once
    batched_obs = jax.vmap(
        lambda p: liars_poker_jax.observation_tensor(
            state, config, p, include_history=False
        )
    )(jnp.arange(config.num_players, dtype=jnp.int32))
    self.assertEqual(batched_obs.shape, (config.num_players, expected_size))


if __name__ == "__main__":
  absltest.main()
