/**
 * Operator identity, the server-held DRES session handshake and the current DRES task.
 *
 * Credentials and session tokens never reach the browser: the backend maps the
 * operator id to its DRES login (`/dres/session/{user_id}`). Only the operator id
 * is persisted in localStorage.
 */
import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import {
  connectDres,
  disconnectDres,
  getCurrentTask,
  getDresSession,
} from '../../../api/dres';

export const VBS_USER_ID_STORAGE_KEY = 'hcmai_user_id';

const SESSION_REJECTED_MESSAGE = 'DRES rejected this cached session. Connect the participant again before submitting.';
const TASK_LOOKUP_FAILED_MESSAGE = 'Could not load the current DRES task.';

const VbsSessionContext = createContext(null);

const readStoredUserId = () => {
  try {
    return window.localStorage.getItem(VBS_USER_ID_STORAGE_KEY)?.trim() || '';
  } catch {
    return '';
  }
};

const writeStoredUserId = (value) => {
  try {
    if (value) window.localStorage.setItem(VBS_USER_ID_STORAGE_KEY, value);
    else window.localStorage.removeItem(VBS_USER_ID_STORAGE_KEY);
  } catch {
    // A restricted storage context must not prevent connecting or unlocking.
  }
};

/** Own the browser-safe participant identity, backend session handshake and current task. */
export const VbsSessionProvider = ({ children }) => {
  const [initialUserId] = useState(readStoredUserId);
  const [draftUserId, setDraftUserIdState] = useState(initialUserId);
  const [connectedUserId, setConnectedUserId] = useState('');
  const [connectionState, setConnectionState] = useState(initialUserId ? 'connecting' : 'editing');
  const [error, setError] = useState('');
  const [currentTask, setCurrentTask] = useState(null);
  const [taskError, setTaskError] = useState('');
  const requestGenerationRef = useRef(0);
  const taskGenerationRef = useRef(0);
  const restorePromiseRef = useRef(null);

  const clearTask = useCallback(() => {
    ++taskGenerationRef.current;
    setCurrentTask(null);
    setTaskError('');
  }, []);

  const refreshTask = useCallback(async (userId = connectedUserId) => {
    const targetUserId = (userId || '').trim();
    if (!targetUserId) {
      clearTask();
      return null;
    }
    // Only the latest lookup may write: a slow answer for an old task must not win.
    const generation = ++taskGenerationRef.current;
    try {
      const task = await getCurrentTask(targetUserId);
      if (taskGenerationRef.current !== generation) return null;
      setCurrentTask(task);
      setTaskError('');
      return task;
    } catch (taskLookupError) {
      if (taskGenerationRef.current !== generation) return null;
      setCurrentTask(null);
      setTaskError(taskLookupError?.message || TASK_LOOKUP_FAILED_MESSAGE);
      return null;
    }
  }, [connectedUserId, clearTask]);

  const setDraftUserId = useCallback((value) => {
    setDraftUserIdState(String(value ?? ''));
    setError('');
    setConnectionState((current) => (current === 'connected' ? current : 'editing'));
  }, []);

  const connect = useCallback(async () => {
    const userId = draftUserId.trim();
    if (!userId || connectionState === 'connecting') return false;

    const generation = ++requestGenerationRef.current;
    setConnectionState('connecting');
    setError('');
    try {
      const status = await connectDres(userId);
      if (!status.connected) throw new Error('The backend did not establish a DRES session.');
      if (requestGenerationRef.current !== generation) return false;
      setDraftUserIdState(userId);
      setConnectedUserId(userId);
      setConnectionState('connected');
      writeStoredUserId(userId);
      return true;
    } catch (connectError) {
      if (requestGenerationRef.current === generation) {
        setConnectedUserId('');
        setConnectionState('error');
        setError(connectError.message || 'Could not connect this VBS User ID.');
        if (readStoredUserId() !== userId) writeStoredUserId('');
      }
      return false;
    }
  }, [connectionState, draftUserId]);

  const disconnect = useCallback(async () => {
    const userId = connectedUserId;
    ++requestGenerationRef.current;
    setConnectedUserId('');
    setConnectionState('editing');
    setError('');
    clearTask();
    writeStoredUserId('');
    if (!userId) return;

    try {
      await disconnectDres(userId);
    } catch (disconnectError) {
      setConnectionState('error');
      setError(disconnectError.message || 'Could not clear the backend VBS session.');
    }
  }, [connectedUserId, clearTask]);

  const invalidateSession = useCallback((userId) => {
    const rejectedUserId = typeof userId === 'string' ? userId.trim() : '';
    if (!rejectedUserId || rejectedUserId !== connectedUserId) return false;

    ++requestGenerationRef.current;
    setConnectedUserId('');
    setConnectionState('editing');
    clearTask();
    setError(SESSION_REJECTED_MESSAGE);
    writeStoredUserId('');
    return true;
  }, [connectedUserId, clearTask]);

  // Every successful connect or restore loads the task DRES is currently running.
  useEffect(() => {
    if (connectedUserId) refreshTask(connectedUserId);
    else clearTask();
  }, [connectedUserId, refreshTask, clearTask]);

  useEffect(() => {
    const storedUserId = initialUserId;
    if (!storedUserId) return undefined;

    setDraftUserIdState(storedUserId);
    setConnectionState('connecting');
    const generation = ++requestGenerationRef.current;
    let cancelled = false;

    // React StrictMode can replay mount effects. Share one status/reconnect
    // operation so a disconnected participant is never connected twice.
    if (!restorePromiseRef.current) {
      restorePromiseRef.current = (async () => {
        const status = await getDresSession(storedUserId);
        return status.connected ? status : connectDres(storedUserId);
      })();
    }
    restorePromiseRef.current
      .then((status) => {
        if (cancelled || requestGenerationRef.current !== generation) return;
        if (!status.connected) throw new Error('The backend did not restore a DRES session.');
        setDraftUserIdState(storedUserId);
        setConnectedUserId(storedUserId);
        setConnectionState('connected');
        setError('');
        writeStoredUserId(storedUserId);
      })
      .catch((restoreError) => {
        if (cancelled || requestGenerationRef.current !== generation) return;
        setConnectedUserId('');
        setConnectionState('error');
        setError(restoreError.message || 'Could not reconnect this VBS User ID.');
      });

    return () => { cancelled = true; };
  }, [initialUserId]);

  const value = useMemo(() => ({
    draftUserId,
    setDraftUserId,
    connectedUserId,
    connectionState,
    error,
    currentTask,
    taskError,
    refreshTask,
    connect,
    disconnect,
    invalidateSession,
  }), [
    draftUserId,
    setDraftUserId,
    connectedUserId,
    connectionState,
    error,
    currentTask,
    taskError,
    refreshTask,
    connect,
    disconnect,
    invalidateSession,
  ]);

  return <VbsSessionContext.Provider value={value}>{children}</VbsSessionContext.Provider>;
};

/** Read the participant draft, handshake state, connected identity and current task. */
export const useVbsSession = () => {
  const context = useContext(VbsSessionContext);
  return context || {};
};
