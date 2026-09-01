import React, { useState, useEffect } from 'react';
import { CheckCircle2, Circle, Plus, Trash2, Tag, Calendar, AlertCircle, Sparkles, Filter } from 'lucide-react';
import { getTasks, createTask, toggleTask, deleteTask } from '../services/api';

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
      console.error(err);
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
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 p-6 rounded-2xl bg-slate-900/60 border border-slate-800">
        <div>
          <div className="flex items-center space-x-2">
            <h2 className="text-xl font-bold text-white">Fullstack Task &amp; Feature Tracker</h2>
            <span className="px-2.5 py-0.5 text-xs font-semibold rounded-full bg-cyan-950 text-cyan-400 border border-cyan-800/50">
              Live SQLite / In-Memory Store
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Create, update, and manage project items. State is persisted directly in the Rudy C-Native backend.
          </p>
        </div>

        {/* Progress Bar Mini Card */}
        <div className="w-full md:w-64 p-3 rounded-xl bg-slate-950/80 border border-slate-800">
          <div className="flex justify-between text-xs font-semibold text-slate-300 mb-1.5">
            <span>Completion Rate</span>
            <span className="text-cyan-400 font-mono">{progressPercent}% ({completedCount}/{tasks.length})</span>
          </div>
          <div className="w-full bg-slate-800 h-2 rounded-full overflow-hidden">
            <div
              className="bg-gradient-to-r from-cyan-500 via-sky-400 to-emerald-400 h-full transition-all duration-500"
              style={{ width: `${progressPercent}%` }}
            />
          </div>
        </div>
      </div>

      {/* Task Creation Form */}
      <form onSubmit={handleCreate} className="p-6 rounded-2xl bg-slate-900/80 border border-slate-800 space-y-4">
        <div className="flex items-center space-x-2">
          <Sparkles className="w-4 h-4 text-cyan-400" />
          <h3 className="font-semibold text-sm text-slate-200 uppercase tracking-wider">Add New Task</h3>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-12 gap-3">
          {/* Title Input */}
          <div className="md:col-span-6">
            <input
              type="text"
              value={newTitle}
              onChange={(e) => setNewTitle(e.target.value)}
              placeholder="e.g. Implement WebSocket real-time chat with Rudy..."
              className="w-full px-4 py-2.5 rounded-xl bg-slate-950 border border-slate-800 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-cyan-500 focus:ring-1 focus:ring-cyan-500"
              required
            />
          </div>

          {/* Category Dropdown */}
          <div className="md:col-span-2">
            <select
              value={newCategory}
              onChange={(e) => setNewCategory(e.target.value)}
              className="w-full px-3 py-2.5 rounded-xl bg-slate-950 border border-slate-800 text-sm text-slate-200 focus:outline-none focus:border-cyan-500"
            >
              {categories.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </div>

          {/* Priority Dropdown */}
          <div className="md:col-span-2">
            <select
              value={newPriority}
              onChange={(e) => setNewPriority(e.target.value)}
              className="w-full px-3 py-2.5 rounded-xl bg-slate-950 border border-slate-800 text-sm text-slate-200 focus:outline-none focus:border-cyan-500"
            >
              {priorities.map((p) => (
                <option key={p} value={p}>{p} Priority</option>
              ))}
            </select>
          </div>

          {/* Submit Button */}
          <div className="md:col-span-2">
            <button
              type="submit"
              disabled={isSubmitting || !newTitle.trim()}
              className="w-full flex items-center justify-center space-x-2 px-4 py-2.5 rounded-xl bg-gradient-to-r from-cyan-600 to-indigo-600 hover:from-cyan-500 hover:to-indigo-500 text-white text-sm font-semibold shadow-md shadow-cyan-600/20 disabled:opacity-50 transition-all"
            >
              <Plus className="w-4 h-4" />
              <span>{isSubmitting ? 'Saving...' : 'Add Task'}</span>
            </button>
          </div>
        </div>
      </form>

      {/* Filter Tabs */}
      <div className="flex items-center space-x-2 overflow-x-auto pb-1 scrollbar-none">
        <Filter className="w-4 h-4 text-slate-400 mr-1" />
        <button
          onClick={() => setFilterCategory('ALL')}
          className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
            filterCategory === 'ALL'
              ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/50'
              : 'text-slate-400 bg-slate-900/50 hover:bg-slate-800 border border-slate-800'
          }`}
        >
          All ({tasks.length})
        </button>
        {categories.map((cat) => {
          const count = tasks.filter((t) => t.category.toLowerCase() === cat.toLowerCase()).length;
          return (
            <button
              key={cat}
              onClick={() => setFilterCategory(cat)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                filterCategory.toLowerCase() === cat.toLowerCase()
                  ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/50'
                  : 'text-slate-400 bg-slate-900/50 hover:bg-slate-800 border border-slate-800'
              }`}
            >
              {cat} ({count})
            </button>
          );
        })}
      </div>

      {/* Task List */}
      <div className="space-y-2.5">
        {filteredTasks.length === 0 ? (
          <div className="p-12 text-center rounded-2xl bg-slate-900/30 border border-dashed border-slate-800">
            <AlertCircle className="w-8 h-8 mx-auto text-slate-600 mb-2" />
            <p className="text-sm text-slate-400">No tasks found in this category.</p>
          </div>
        ) : (
          filteredTasks.map((task) => {
            const isHigh = task.priority.toLowerCase() === 'high';
            const isMed = task.priority.toLowerCase() === 'medium';
            const priorityBadge = isHigh
              ? 'bg-rose-950/60 text-rose-300 border-rose-800/40'
              : isMed
              ? 'bg-amber-950/60 text-amber-300 border-amber-800/40'
              : 'bg-slate-800 text-slate-300 border-slate-700';

            return (
              <div
                key={task.id}
                className={`group flex items-center justify-between p-4 rounded-xl border transition-all duration-200 ${
                  task.completed
                    ? 'bg-slate-950/40 border-slate-800/40 opacity-75'
                    : 'bg-slate-900/70 border-slate-800/80 hover:border-slate-700 hover:bg-slate-900'
                }`}
              >
                <div className="flex items-center space-x-3.5 min-w-0">
                  <button
                    onClick={() => handleToggle(task.id)}
                    className="flex-shrink-0 text-slate-400 hover:text-cyan-400 transition-colors"
                  >
                    {task.completed ? (
                      <CheckCircle2 className="w-5 h-5 text-emerald-400" />
                    ) : (
                      <Circle className="w-5 h-5 text-slate-500 hover:text-cyan-400" />
                    )}
                  </button>

                  <div className="min-w-0">
                    <p
                      className={`text-sm font-medium tracking-tight truncate ${
                        task.completed ? 'line-through text-slate-500' : 'text-slate-200'
                      }`}
                    >
                      {task.title}
                    </p>
                    <div className="flex items-center space-x-2 mt-1">
                      <span className="inline-flex items-center text-[10px] font-medium text-slate-400">
                        <Tag className="w-3 h-3 mr-1 text-slate-500" />
                        {task.category}
                      </span>
                      <span className="text-slate-600">•</span>
                      <span className="inline-flex items-center text-[10px] font-medium text-slate-400">
                        <Calendar className="w-3 h-3 mr-1 text-slate-500" />
                        {task.created_at || 'Recently'}
                      </span>
                    </div>
                  </div>
                </div>

                <div className="flex items-center space-x-3">
                  <span className={`text-[10px] font-semibold uppercase px-2 py-0.5 rounded-md border ${priorityBadge}`}>
                    {task.priority}
                  </span>

                  <button
                    onClick={() => handleDelete(task.id)}
                    className="opacity-0 group-hover:opacity-100 p-1.5 rounded-lg text-slate-500 hover:text-rose-400 hover:bg-rose-950/40 transition-all"
                    title="Delete task"
                  >
                    <Trash2 className="w-4 h-4" />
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
