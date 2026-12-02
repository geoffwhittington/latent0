import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import { getMe } from '../utils/api';

const STORAGE_KEY = 'latent0_session_v1';

function readStoredSession() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed?.userToken) return null;
    return parsed;
  } catch {
    return null;
  }
}

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [session, setSession] = useState(() => readStoredSession());
  const [me, setMe] = useState(null);
  const [loading, setLoading] = useState(() => Boolean(readStoredSession()?.userToken));

  const saveSession = useCallback((next) => {
    setSession(next);
    if (next) {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } else {
      localStorage.removeItem(STORAGE_KEY);
    }
  }, []);

  const refreshMe = useCallback(
    async (tokenOverride) => {
      const token = tokenOverride || session?.userToken;
      if (!token) {
        setMe(null);
        setLoading(false);
        return null;
      }
      try {
        const data = await getMe(token);
        setMe(data);
        return data;
      } catch (err) {
        if (err.status === 401) {
          saveSession(null);
          setMe(null);
        }
        throw err;
      } finally {
        setLoading(false);
      }
    },
    [session?.userToken, saveSession]
  );

  useEffect(() => {
    if (session?.userToken) {
      refreshMe(session.userToken).catch(() => {});
    } else {
      setLoading(false);
    }
  }, []);

  const loginWithTokens = useCallback(
    async ({ userToken, apiToken = '', contributorToken = '' }) => {
      const trimmedUser = userToken.trim();
      const profile = await getMe(trimmedUser);
      const next = {
        userId: profile.user_id,
        userToken: trimmedUser,
        apiToken: apiToken.trim(),
        contributorToken: contributorToken.trim(),
      };
      saveSession(next);
      setMe(profile);
      return profile;
    },
    [saveSession]
  );

  const setActiveApiToken = useCallback(
    (apiToken) => {
      if (!session) return;
      saveSession({ ...session, apiToken: apiToken.trim() });
    },
    [session, saveSession]
  );

  const setActiveContributorToken = useCallback(
    (contributorToken) => {
      if (!session) return;
      saveSession({ ...session, contributorToken: contributorToken.trim() });
    },
    [session, saveSession]
  );

  const logout = useCallback(() => {
    saveSession(null);
    setMe(null);
  }, [saveSession]);

  return (
    <AuthContext.Provider
      value={{
        session,
        me,
        loading,
        isAuthenticated: Boolean(session?.userToken),
        loginWithTokens,
        setActiveApiToken,
        setActiveContributorToken,
        refreshMe,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider');
  return ctx;
}
