import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { authApi, getStoredToken, setStoredToken } from "../api/client.js";
import { useToast } from "./ToastContext.jsx";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);
  const { addToast } = useToast();

  useEffect(() => {
    let active = true;
    async function hydrate() {
      const token = getStoredToken();
      if (!token) {
        if (active) setLoading(false);
        return;
      }
      try {
        const me = await authApi.me();
        if (active) setUser(me);
      } catch {
        setStoredToken(null);
        if (active) setUser(null);
      } finally {
        if (active) setLoading(false);
      }
    }
    hydrate();
    return () => {
      active = false;
    };
  }, []);

  const login = useCallback(
    async (credentials) => {
      const data = await authApi.login(credentials);
      setStoredToken(data.access_token);
      setUser(data.user);
      addToast(`Welcome back, ${data.user.full_name}`, "success");
      return data.user;
    },
    [addToast]
  );

  const register = useCallback(
    async (payload) => {
      const data = await authApi.register(payload);
      setStoredToken(data.access_token);
      setUser(data.user);
      addToast("Account created successfully.", "success");
      return data.user;
    },
    [addToast]
  );

  const logout = useCallback(async () => {
    try {
      if (getStoredToken()) {
        await authApi.logout();
      }
    } catch {
      // Ignore network/expiry errors on logout and always clear client session
    } finally {
      setStoredToken(null);
      setUser(null);
      addToast("Logged out securely.", "info");
    }
  }, [addToast]);

  const updateProfile = useCallback(
    async (fullName) => {
      const updated = await authApi.updateProfile({ full_name: fullName });
      setUser(updated);
      addToast("Profile updated successfully.", "success");
      return updated;
    },
    [addToast]
  );

  const changePassword = useCallback(
    async (currentPassword, newPassword) => {
      const res = await authApi.changePassword({
        current_password: currentPassword,
        new_password: newPassword,
      });
      if (res?.access_token) {
        setStoredToken(res.access_token);
      }
      if (res?.user) {
        setUser(res.user);
      }
      addToast(res?.message || "Password updated successfully.", "success");
      return res;
    },
    [addToast]
  );

  return (
    <AuthContext.Provider
      value={{ user, loading, login, register, logout, updateProfile, changePassword }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used within AuthProvider");
  }
  return ctx;
}
