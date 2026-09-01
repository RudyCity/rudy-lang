import React, { useState, useEffect } from 'react';
import { CheckCircle2, Circle, Plus, Trash2, Tag, Calendar, AlertCircle, Sparkles, Filter } from 'lucide-react';
import { getTasks, createTask, toggleTask, deleteTask } from '../services/api';

const CATEGORIES = ['Frontend', 'Backend', 'Fullstack', 'DevOps', 'Core'];
const PRIORITIES = ['Low', 'Medium', 'High'];

export default function TaskManager({ tasks: propTasks, onRefresh }) {
  const [internalTasks, setInternalTasks] = useState([]);
  const [newTitle, setNewTitle] = useState('');
  const [newCategory, setNewCategory] = useState('Frontend');
  const [newPriority, setNewPriority] = useState('Medium');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [filterCategory, setFilterCategory] = useState('ALL');

  const loadTasks = async () => {
    try {
      const res = await getTasks();
      setInternalTasks(res.tasks || []);
    } catch (err) {
      console.error('Failed to load tasks:', err);
    }
  };

  useEffect(() => {
    if (!propTasks) {
      loadTasks();
    }
  }, [propTasks]);

  const tasks = propTasks || internalTasks;

  const handleCreate = async (e) => {
    e.preventDefault();
    if (!newTitle.trim()) return;

    setIsSubmitting(true);
    try {
      await createTask({
        title: newTitle.trim(),
        category: newCategory,
        priority: newPriority,
      });
      setNewTitle('');
      if (onRefresh) onRefresh();
      else loadTasks();
    } catch (err) {
      console.error('Failed to create task:', err);
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleToggle = async (id) => {
    try {
      await toggleTask(id);
      if (onRefresh) onRefresh();
      else loadTasks();
    } catch (err) {
      console.error('Failed to toggle task:', err);
    }
  };

  const handleDelete = async (id) => {
    try {
      await deleteTask(id);
      if (onRefresh) onRefresh();
      else loadTasks();
    } catch (err) {
      console.error('Failed to delete task:', err);
    }
  };

  const filteredTasks = tasks.filter((t) => {
    if (filterCategory === 'ALL') return true;
    return t.category.toLowerCase() === filterCategory.toLowerCase();
  });

  const completedCount = tasks.filter((t) => t.completed).length;
  const progressPercent = tasks.length > 0 ? Math.round((completedCount / tasks.length) * 100) : 0;

  return (
    <div className="space-y-6">
      {/* Header & Stats Overview */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 p-6 rounded-xl bg-zinc-900/60 border border-zinc-800/80">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-lg font-bold text-zinc-100">Project Task &amp; Feature Store</h2>
            <span className="px-2.5 py-0.5 text-xs font-mono rounded-md bg-zinc-900 text-cyan-400 border border-zinc-800">
              SQLite C-Native Backend
            </span>
          </div>
          <p className="mt-1 text-xs text-zinc-400">
            Create, update, and toggle tasks. Changes persist in the embedded SQLite runtime.
          </p>
        </div>

        {/* Progress Mini Card */}
        <div className="w-full md:w-64 p-3 rounded-lg bg-zinc-950/80 border border-zinc-800/80">
          <div className="flex justify-between text-xs font-medium text-zinc-300 mb-1.5">
            <span>Completion Rate</span>
            <span className="text-cyan-400 font-mono">{progressPercent}% ({completedCount}/{tasks.length})</span>
          </div>
          <div className="w-full bg-zinc-800 h-1.5 rounded-full overflow-hidden">
            <div
              className="bg-cyan-500 h-full transition-all duration-300"
              style={{ width: `${progressPercent}%` }}
            />
          </div>
        </div>
      </div>

      {/* Task Creation Form */}
      <form onSubmit={handleCreate} className="p-5 rounded-xl bg-zinc-900/70 border border-zinc-800/80 space-y-3">
        <div className="flex items-center gap-2">
          <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
          <h3 className="font-semibold text-xs text-zinc-300 uppercase tracking-wider font-mono">Create Task</h3>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5">
          {/* Title Input */}
          <div className="md:col-span-6">
            <input
              type="text"
              value={newTitle}
              onChange={(e) => setNewTitle(e.target.value)}
              placeholder="e.g. Implement WebSocket real-time chat pipeline in Rudy..."
              className="w-full px-3.5 py-2 rounded-lg bg-zinc-950 border border-zinc-800 text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-cyan-500/60 focus:ring-1 focus:ring-cyan-500/50"
              required
            />
          </div>

          {/* Category Dropdown */}
          <div className="md:col-span-2">
            <select
              value={newCategory}
              onChange={(e) => setNewCategory(e.target.value)}
              className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 text-xs text-zinc-200 focus:outline-none focus:border-cyan-500/60"
            >
              {CATEGORIES.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </div>

          {/* Priority Dropdown */}
          <div className="md:col-span-2">
            <select
              value={newPriority}
              onChange={(e) => setNewPriority(e.target.value)}
              className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 text-xs text-zinc-200 focus:outline-none focus:border-cyan-500/60"
            >
              {PRIORITIES.map((p) => (
                <option key={p} value={p}>{p} Priority</option>
              ))}
            </select>
          </div>

          {/* Submit Button */}
          <div className="md:col-span-2">
            <button
              type="submit"
              disabled={isSubmitting || !newTitle.trim()}
              className="w-full flex items-center justify-center gap-1.5 px-4 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-zinc-950 text-xs font-bold shadow-sm transition-all disabled:opacity-50 active:scale-[0.98] cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>{isSubmitting ? 'Saving...' : 'Add Task'}</span>
            </button>
          </div>
        </div>
      </form>

      {/* Filter Tabs */}
      <div className="flex items-center gap-1.5 overflow-x-auto pb-1 scrollbar-none">
        <Filter className="w-3.5 h-3.5 text-zinc-500 mr-1" />
        <button
          onClick={() => setFilterCategory('ALL')}
          className={`px-2.5 py-1 rounded-md text-xs font-medium transition-all ${
            filterCategory === 'ALL'
              ? 'bg-zinc-800 text-cyan-300 border border-zinc-700 font-semibold'
              : 'text-zinc-400 bg-zinc-900/60 hover:bg-zinc-800 border border-zinc-800/80'
          }`}
        >
          All ({tasks.length})
        </button>
        {CATEGORIES.map((cat) => {
          const count = tasks.filter((t) => t.category.toLowerCase() === cat.toLowerCase()).length;
          return (
            <button
              key={cat}
              onClick={() => setFilterCategory(cat)}
              className={`px-2.5 py-1 rounded-md text-xs font-medium transition-all ${
                filterCategory.toLowerCase() === cat.toLowerCase()
                  ? 'bg-zinc-800 text-cyan-300 border border-zinc-700 font-semibold'
                  : 'text-zinc-400 bg-zinc-900/60 hover:bg-zinc-800 border border-zinc-800/80'
              }`}
            >
              {cat} ({count})
            </button>
          );
        })}
      </div>

      {/* Task List */}
      <div className="space-y-2">
        {filteredTasks.length === 0 ? (
          <div className="p-12 text-center rounded-xl bg-zinc-900/30 border border-dashed border-zinc-800">
            <AlertCircle className="w-6 h-6 mx-auto text-zinc-600 mb-2" />
            <p className="text-xs text-zinc-400">No tasks found in this category.</p>
          </div>
        ) : (
          filteredTasks.map((task) => {
            const isHigh = task.priority?.toLowerCase() === 'high';
            const isMed = task.priority?.toLowerCase() === 'medium';
            const priorityBadge = isHigh
              ? 'bg-rose-950/40 text-rose-300 border-rose-900/50'
              : isMed
              ? 'bg-amber-950/40 text-amber-300 border-amber-900/50'
              : 'bg-zinc-800 text-zinc-400 border-zinc-700/60';

            return (
              <div
                key={task.id}
                className={`group flex items-center justify-between p-3.5 rounded-lg border transition-all duration-150 ${
                  task.completed
                    ? 'bg-zinc-950/40 border-zinc-850 opacity-60'
                    : 'bg-zinc-900/60 border-zinc-800/80 hover:border-zinc-700 hover:bg-zinc-900/80'
                }`}
              >
                <div className="flex items-center gap-3 min-w-0">
                  <button
                    onClick={() => handleToggle(task.id)}
                    className="shrink-0 text-zinc-500 hover:text-cyan-400 transition-colors cursor-pointer"
                  >
                    {task.completed ? (
                      <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                    ) : (
                      <Circle className="w-4 h-4 text-zinc-600 group-hover:text-cyan-400" />
                    )}
                  </button>

                  <div className="min-w-0">
                    <p
                      className={`text-xs font-medium tracking-tight truncate ${
                        task.completed ? 'line-through text-zinc-500' : 'text-zinc-200'
                      }`}
                    >
                      {task.title}
                    </p>
                    <div className="flex items-center gap-2 mt-0.5">
                      <span className="inline-flex items-center text-[10px] text-zinc-500 font-mono">
                        <Tag className="w-2.5 h-2.5 mr-1" />
                        {task.category}
                      </span>
                      <span className="text-zinc-700">•</span>
                      <span className="inline-flex items-center text-[10px] text-zinc-500 font-mono">
                        <Calendar className="w-2.5 h-2.5 mr-1" />
                        {task.created_at || 'Recently'}
                      </span>
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-2.5 shrink-0">
                  <span className={`text-[10px] font-mono font-medium px-2 py-0.5 rounded border ${priorityBadge}`}>
                    {task.priority}
                  </span>

                  <button
                    onClick={() => handleDelete(task.id)}
                    className="opacity-0 group-hover:opacity-100 p-1 rounded text-zinc-500 hover:text-rose-400 hover:bg-zinc-800 transition-all cursor-pointer"
                    title="Delete task"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
