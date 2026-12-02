//! Pool-scoped credit accounting, idempotent append-only ledger, spending grants,
//! atomic reserve/settle/release, and zero-cost own-worker execution (Section 11).

use chrono::{DateTime, Datelike, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use uuid::Uuid;

/// Append-only ledger entry kinds. Credits are never conflated with fiat money.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LedgerKind {
    Purchase,
    Earn,
    Charge,
    TransferIn,
    TransferOut,
    Grant,
    Fee,
    Adjust,
}

/// Immutable append-only credit ledger entry scoped to a pool.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolLedgerEntry {
    pub id: Uuid,
    pub pool_id: Uuid,
    /// Unique idempotency key preventing duplicate earnings, double spending, and replay attacks.
    pub idempotency_key: String,
    pub kind: LedgerKind,
    /// Positive = credit, negative = debit.
    pub amount: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor_user_id: Option<Uuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<Uuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_id: Option<String>,
    #[serde(default)]
    pub note: String,
    pub created_at: DateTime<Utc>,
}

/// Controlled credit spending grant from a pool to a user, service account, or another pool.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreditSpendingGrant {
    pub id: Uuid,
    pub credit_owner_pool_id: Uuid,
    pub authorized_user_id: Option<Uuid>,
    pub authorized_source_pool_id: Option<Uuid>,
    pub authorized_service_account_id: Option<Uuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_request_limit: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub daily_limit: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monthly_limit: Option<i64>,
    #[serde(default)]
    pub allowed_models: BTreeSet<String>,
    #[serde(default)]
    pub allowed_execution_pool_ids: BTreeSet<Uuid>,
    #[serde(default)]
    pub allow_public_network: bool,
    pub created_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revoked_at: Option<DateTime<Utc>>,
}

impl CreditSpendingGrant {
    pub fn is_active(&self, now: DateTime<Utc>) -> bool {
        self.revoked_at.is_none() && self.expires_at.is_none_or(|e| e > now)
    }

    pub fn matches_spender(
        &self,
        user_id: Uuid,
        member_pool_ids: &BTreeSet<Uuid>,
        service_account_id: Option<Uuid>,
    ) -> bool {
        if let Some(sa) = self.authorized_service_account_id {
            if service_account_id != Some(sa) {
                return false;
            }
        }
        if let Some(uid) = self.authorized_user_id {
            if uid != user_id {
                return false;
            }
        }
        if let Some(src) = self.authorized_source_pool_id {
            if !member_pool_ids.contains(&src) {
                return false;
            }
        }
        self.authorized_user_id.is_some()
            || self.authorized_source_pool_id.is_some()
            || self.authorized_service_account_id.is_some()
    }
}

/// Active credit reservation for an in-flight inference session.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreditReservation {
    pub session_id: Uuid,
    pub pool_id: Uuid,
    pub spender_user_id: Uuid,
    pub grant_id: Option<Uuid>,
    pub model_id: String,
    pub reserved: i64,
    pub settled_charge: Option<i64>,
    pub state: ReservationState,
    pub created_at: DateTime<Utc>,
    pub expires_at: DateTime<Utc>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReservationState {
    Reserved,
    Settled,
    Released,
    Expired,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PoolBalanceSummary {
    pub pool_id: Uuid,
    pub balance: i64,
    pub held: i64,
    pub available: i64,
    pub earned_total: i64,
    pub spent_total: i64,
    pub purchased_total: i64,
}

/// Atomic, idempotent pool credit ledger engine.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CreditLedgerEngine {
    pub entries: Vec<PoolLedgerEntry>,
    pub seen_keys: BTreeSet<String>,
    pub reservations: BTreeMap<Uuid, CreditReservation>,
    pub spending_grants: Vec<CreditSpendingGrant>,
}

impl CreditLedgerEngine {
    /// Append an entry idempotently. Duplicate `idempotency_key` is a safe no-op returning `Ok(false)`.
    pub fn append(&mut self, entry: PoolLedgerEntry) -> Result<bool, String> {
        if entry.idempotency_key.trim().is_empty() {
            return Err("idempotency_key is required".into());
        }
        if self.seen_keys.contains(&entry.idempotency_key) {
            return Ok(false);
        }
        self.seen_keys.insert(entry.idempotency_key.clone());
        self.entries.push(entry);
        Ok(true)
    }

    pub fn pool_balance(&self, pool_id: Uuid, now: DateTime<Utc>) -> PoolBalanceSummary {
        let mut balance = 0i64;
        let mut earned = 0i64;
        let mut spent = 0i64;
        let mut purchased = 0i64;
        for e in self.entries.iter().filter(|e| e.pool_id == pool_id) {
            balance += e.amount;
            match e.kind {
                LedgerKind::Earn => earned += e.amount.max(0),
                LedgerKind::Charge => spent += (-e.amount).max(0),
                LedgerKind::Purchase | LedgerKind::Grant => purchased += e.amount.max(0),
                _ => {}
            }
        }
        let held: i64 = self
            .reservations
            .values()
            .filter(|r| r.pool_id == pool_id && r.state == ReservationState::Reserved && r.expires_at > now)
            .map(|r| r.reserved)
            .sum();
        PoolBalanceSummary {
            pool_id,
            balance,
            held,
            available: balance - held,
            earned_total: earned,
            spent_total: spent,
            purchased_total: purchased,
        }
    }

    /// Total credits spent or currently held by `spender` under `grant_id` today and this month.
    pub fn grant_usage(&self, grant_id: Uuid, now: DateTime<Utc>) -> (i64, i64) {
        let mut daily = 0i64;
        let mut monthly = 0i64;
        for r in self.reservations.values().filter(|r| r.grant_id == Some(grant_id)) {
            let amt = match r.state {
                ReservationState::Reserved if r.expires_at > now => r.reserved,
                ReservationState::Settled => r.settled_charge.unwrap_or(0),
                _ => 0,
            };
            if amt == 0 {
                continue;
            }
            if r.created_at.year() == now.year() && r.created_at.month() == now.month() {
                monthly += amt;
                if r.created_at.day() == now.day() {
                    daily += amt;
                }
            }
        }
        (daily, monthly)
    }

    /// Atomically reserve credits for external compute.
    /// Own-worker inference (`amount == 0`) requires zero credits and succeeds immediately.
    pub fn reserve(
        &mut self,
        session_id: Uuid,
        pool_id: Uuid,
        spender_user_id: Uuid,
        grant_id: Option<Uuid>,
        model_id: &str,
        amount: i64,
        ttl_secs: i64,
        now: DateTime<Utc>,
    ) -> Result<CreditReservation, String> {
        if let Some(existing) = self.reservations.get(&session_id) {
            return Ok(existing.clone());
        }
        if amount < 0 {
            return Err("reservation amount cannot be negative".into());
        }
        if amount > 0 {
            if let Some(gid) = grant_id {
                let grant = self
                    .spending_grants
                    .iter()
                    .find(|g| g.id == gid && g.credit_owner_pool_id == pool_id)
                    .ok_or_else(|| "spending grant not found".to_owned())?;
                if !grant.is_active(now) {
                    return Err("spending grant expired or revoked".into());
                }
                if !grant.allowed_models.is_empty() && !grant.allowed_models.contains(model_id) {
                    return Err(format!("model '{model_id}' is not allowed by spending grant"));
                }
                if let Some(per_req) = grant.per_request_limit {
                    if amount > per_req {
                        return Err(format!("reservation {amount} exceeds per-request limit {per_req}"));
                    }
                }
                let (daily_used, monthly_used) = self.grant_usage(gid, now);
                if let Some(daily_lim) = grant.daily_limit {
                    if daily_used + amount > daily_lim {
                        return Err(format!("exceeds daily spending limit ({daily_used} + {amount} > {daily_lim})"));
                    }
                }
                if let Some(monthly_lim) = grant.monthly_limit {
                    if monthly_used + amount > monthly_lim {
                        return Err(format!("exceeds monthly spending limit ({monthly_used} + {amount} > {monthly_lim})"));
                    }
                }
            }
            let bal = self.pool_balance(pool_id, now);
            if bal.available < amount {
                return Err(format!("insufficient credits: {} available, {} required", bal.available, amount));
            }
        }
        let res = CreditReservation {
            session_id,
            pool_id,
            spender_user_id,
            grant_id,
            model_id: model_id.to_owned(),
            reserved: amount,
            settled_charge: None,
            state: ReservationState::Reserved,
            created_at: now,
            expires_at: now + chrono::Duration::seconds(ttl_secs.max(1)),
        };
        self.reservations.insert(session_id, res.clone());
        Ok(res)
    }

    /// Atomically settle a session: charge `actual_charge <= reserved`, release remainder,
    /// and distribute worker earnings (80% default) proportionally by verified replies.
    /// Completely idempotent per `(session_id, worker_id)`.
    pub fn settle(
        &mut self,
        session_id: Uuid,
        actual_charge: i64,
        verified_worker_payouts: &[(Uuid, String, i64)], // (worker_pool_id, worker_id, verified_replies)
        worker_share_percent: i64,
        now: DateTime<Utc>,
    ) -> Result<(i64, i64), String> {
        let res = self
            .reservations
            .get_mut(&session_id)
            .ok_or_else(|| "reservation not found".to_owned())?;
        if res.state == ReservationState::Settled {
            let charged = res.settled_charge.unwrap_or(0);
            return Ok((charged, res.reserved - charged));
        }
        if res.state != ReservationState::Reserved || res.expires_at <= now {
            return Err("reservation is not active".into());
        }
        let charge = actual_charge.clamp(0, res.reserved);
        let payer_pool = res.pool_id;
        let spender = res.spender_user_id;
        let reserved = res.reserved;
        res.settled_charge = Some(charge);
        res.state = ReservationState::Settled;

        if charge > 0 {
            self.append(PoolLedgerEntry {
                id: Uuid::new_v4(),
                pool_id: payer_pool,
                idempotency_key: format!("session:{session_id}:charge"),
                kind: LedgerKind::Charge,
                amount: -charge,
                actor_user_id: Some(spender),
                session_id: Some(session_id),
                worker_id: None,
                note: format!("settled external compute session {session_id}"),
                created_at: now,
            })?;

            let total_replies: i64 = verified_worker_payouts.iter().map(|(_, _, r)| (*r).max(0)).sum();
            let distributable = (charge * worker_share_percent.clamp(0, 100)) / 100;
            if total_replies > 0 && distributable > 0 {
                let mut paid = 0i64;
                for (idx, (wpool, wid, replies)) in verified_worker_payouts.iter().enumerate() {
                    if *replies <= 0 {
                        continue;
                    }
                    let share = if idx + 1 == verified_worker_payouts.len() {
                        (distributable - paid).max(0)
                    } else {
                        (distributable * *replies) / total_replies
                    };
                    if share > 0 {
                        paid += share;
                        self.append(PoolLedgerEntry {
                            id: Uuid::new_v4(),
                            pool_id: *wpool,
                            idempotency_key: format!("session:{session_id}:earn:{wid}"),
                            kind: LedgerKind::Earn,
                            amount: share,
                            actor_user_id: None,
                            session_id: Some(session_id),
                            worker_id: Some(wid.clone()),
                            note: format!("verified compute ({replies} replies)"),
                            created_at: now,
                        })?;
                    }
                }
            }
        }
        Ok((charge, reserved - charge))
    }

    pub fn release(&mut self, session_id: Uuid) -> Result<(), String> {
        let res = self
            .reservations
            .get_mut(&session_id)
            .ok_or_else(|| "reservation not found".to_owned())?;
        if res.state == ReservationState::Reserved {
            res.state = ReservationState::Released;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ledger_idempotency_and_spending_grant_caps() {
        let mut engine = CreditLedgerEngine::default();
        let pool_a = Uuid::new_v4();
        let pool_w = Uuid::new_v4();
        let alice = Uuid::new_v4();
        let now = Utc::now();

        // Fund pool_a idempotently
        let e = PoolLedgerEntry {
            id: Uuid::new_v4(),
            pool_id: pool_a,
            idempotency_key: "purchase:1".into(),
            kind: LedgerKind::Purchase,
            amount: 500,
            actor_user_id: None,
            session_id: None,
            worker_id: None,
            note: "initial credits".into(),
            created_at: now,
        };
        assert_eq!(engine.append(e.clone()), Ok(true));
        // Duplicate replay is ignored!
        assert_eq!(engine.append(e), Ok(false));
        assert_eq!(engine.pool_balance(pool_a, now).available, 500);

        // Grant Alice 100 credits/day cap
        let grant_id = Uuid::new_v4();
        engine.spending_grants.push(CreditSpendingGrant {
            id: grant_id,
            credit_owner_pool_id: pool_a,
            authorized_user_id: Some(alice),
            authorized_source_pool_id: None,
            authorized_service_account_id: None,
            per_request_limit: Some(80),
            daily_limit: Some(100),
            monthly_limit: Some(1000),
            allowed_models: BTreeSet::new(),
            allowed_execution_pool_ids: BTreeSet::new(),
            allow_public_network: false,
            created_at: now,
            expires_at: None,
            revoked_at: None,
        });

        // Exceeds per-request limit (90 > 80) -> rejected
        assert!(engine.reserve(Uuid::new_v4(), pool_a, alice, Some(grant_id), "m1", 90, 300, now).is_err());

        // Reserve 60 -> ok
        let s1 = Uuid::new_v4();
        assert!(engine.reserve(s1, pool_a, alice, Some(grant_id), "m1", 60, 300, now).is_ok());

        // Concurrent second reservation of 50 -> exceeds daily limit (60 + 50 > 100) -> rejected!
        assert!(engine.reserve(Uuid::new_v4(), pool_a, alice, Some(grant_id), "m1", 50, 300, now).is_err());

        // Settle s1 for 40 -> releases 20, pays worker 32 (80%)
        let (charged, released) = engine.settle(s1, 40, &[(pool_w, "w-1".into(), 10)], 80, now).unwrap();
        assert_eq!((charged, released), (40, 20));
        assert_eq!(engine.pool_balance(pool_a, now).available, 460);
        assert_eq!(engine.pool_balance(pool_w, now).earned_total, 32);

        // Duplicate settle is idempotent (no double charge or duplicate earning!)
        let (c2, r2) = engine.settle(s1, 40, &[(pool_w, "w-1".into(), 10)], 80, now).unwrap();
        assert_eq!((c2, r2), (40, 20));
        assert_eq!(engine.pool_balance(pool_a, now).available, 460);
        assert_eq!(engine.pool_balance(pool_w, now).earned_total, 32);
    }

    #[test]
    fn own_worker_zero_credit_reservation_works_with_zero_balance() {
        let mut engine = CreditLedgerEngine::default();
        let pool = Uuid::new_v4();
        let user = Uuid::new_v4();
        let now = Utc::now();
        let sid = Uuid::new_v4();
        assert!(engine.reserve(sid, pool, user, None, "smollm2-135m", 0, 300, now).is_ok());
        assert_eq!(engine.settle(sid, 0, &[], 80, now).unwrap(), (0, 0));
    }
}
